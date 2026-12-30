"""Two equally high peaks, on data whose peaks are known by hand
(``docs/proofs/equal_peaks.rst``).

Group A is watched from new and inspected once, at ``y``. Group B was working
at ``l`` when it joined and was inspected once, at ``x``. With ``k`` the log of
the share of A still working over that of B there are two peaks exactly if
``y > x`` and ``k > K``, and then both give the shares seen exactly."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval.univariate.parametric._other_peaks import how_far_below

inf = np.inf
#: Ages 1, 2 and 4: ``K = 4``, and ``2 ** shape`` is a root of
#: ``u ** 2 - 5 u + 5``
GOLDEN = (31, 32, 4.0, 10, 20, 1.0, 2.0)


def _late(kA, nA, y, kB, nB, start, x):
    """Group B entered late."""
    return dict(
        x=[y, y, x, x],
        c=[-1, 1, -1, 1],
        n=[kA, nA - kA, kB, nB - kB],
        tl=[0.0, 0.0, start, start],
    )


def _by_hand(kA, nA, y, kB, nB, start, x):
    """The shapes and scales of the best fits, one or two."""
    cA, cB = -np.log1p(-kA / nA), -np.log1p(-kB / nB)
    turn = np.log1p(np.log(x / start) / np.log(y / x)) / np.log(x / start)

    def off(b):
        return y**b / (x**b - start**b) - cA / cB

    if off(turn) >= 0:
        return None
    out = []
    for low, high in ((1e-6, turn), (turn, 400.0 * turn)):
        for _ in range(200):
            mid = 0.5 * (low + high)
            if (off(mid) > 0) == (off(low) > 0):
                low = mid
            else:
                high = mid
        out.append((y / cA ** (1 / mid), mid))
    return np.array(out)


def _fitted(dist, data, **options):
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        model = dist.fit(**data, **options)
    return model, [str(one.message) for one in said]


def _peaks(model):
    peaks = [model.params, *(one.params for one in model.other_peaks)]
    return np.array(sorted(peaks, key=lambda one: one[1]))


@pytest.mark.parametrize("options", [{}, {"solve": True}])
@pytest.mark.parametrize(
    "case",
    [
        GOLDEN,
        (190, 200, 9.0, 30, 100, 2.0, 5.0),
        (95, 100, 30.0, 5, 40, 3.0, 10.0),
        (60, 61, 12.0, 10, 100, 6.0, 7.0),
    ],
)
def test_both_of_two_equal_fits_are_told(case, options):
    model, said = _fitted(sp.Weibull, _late(*case), **options)
    assert model.maximum == "verified"
    np.testing.assert_allclose(_peaks(model), _by_hand(*case), rtol=2e-3)
    assert model.other_peaks[0].below <= 1e-6
    assert model.solution.n_optima == 2
    assert len(said) == 1 and "equally well" in said[0]
    assert "is the better" not in said[0]
    # Both give the shares seen
    kA, nA, y, kB, nB, start, x = case
    for params in _peaks(model):
        one = sp.Weibull.from_params(params)
        assert one.ff(y) == pytest.approx(kA / nA, rel=1e-3)
        share = 1 - one.sf(x) / one.sf(start)
        assert share == pytest.approx(kB / nB, rel=1e-3)


def test_the_roots_of_the_golden_example():
    root = np.array([5 - 5**0.5, 5 + 5**0.5]) / 2
    np.testing.assert_allclose(_by_hand(*GOLDEN)[:, 1], np.log2(root))


@pytest.mark.parametrize("failed", [20, 28, 29])
def test_one_peak_below_the_limit(failed):
    # (k = 1.4, 3 and 3.4 of 4; the shape is that of the ages alone, 1)
    data = _late(failed, *GOLDEN[1:])
    model, said = _fitted(sp.Weibull, data)
    assert model.other_peaks == [] and said == []
    assert model.params[1] == pytest.approx(1.0, abs=1e-3)
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "exactly")


@pytest.mark.parametrize("options", [{}, {"solve": True}])
def test_units_seen_only_because_they_failed(options):
    # 10 of 100 had failed by 1; of 100 that failed by 4, 60 had by 2
    data = dict(
        x=[1, 1, 2, 2],
        c=[-1, 1, -1, 1],
        n=[10, 90, 60, 40],
        tr=[inf, inf, 4, 4],
    )
    model, said = _fitted(sp.Weibull, data, **options)
    assert len(said) == 1 and "equally well" in said[0]
    peaks = _peaks(model)
    assert len(peaks) == 2
    for params in peaks:
        one = sp.Weibull.from_params(params)
        assert one.ff(1) == pytest.approx(0.1, rel=1e-3)
        assert one.ff(2) / one.ff(4) == pytest.approx(0.6, rel=1e-3)


def test_a_gumbel_is_the_same_on_the_log_ages():
    data = _late(*GOLDEN)
    data["x"], data["tl"] = np.log(data["x"]), [-inf, -inf, 0, 0]
    model, said = _fitted(sp.Gumbel, data)
    want = _by_hand(*GOLDEN)
    peaks = np.array([model.params, model.other_peaks[0].params])
    peaks = peaks[np.argsort(-peaks[:, 1])]
    np.testing.assert_allclose(np.exp(peaks[:, 0]), want[:, 0], rtol=1e-3)
    np.testing.assert_allclose(1 / peaks[:, 1], want[:, 1], rtol=1e-3)
    assert len(said) == 1 and "equally well" in said[0]


@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT"])
def test_a_regression_tells_of_an_equal_peak(name):
    # The same units at two values of a covariate, which then does nothing
    data = {key: np.tile(v, 2) for key, v in _late(*GOLDEN).items()}
    Z = np.repeat([[-1.0], [1.0]], 4, axis=0)
    model, said = _fitted(getattr(sp, name), data, Z=Z)
    np.testing.assert_allclose(
        _peaks(model)[:, :2], _by_hand(*GOLDEN), rtol=2e-3
    )
    assert model.other_peaks[0].below == pytest.approx(0, abs=1e-6)
    assert sum("equally well" in one for one in said) == 1


@pytest.mark.parametrize(
    "failed, below, shapes",
    [
        (7, 0.0053938, (0.39389, 2.04918)),
        (8, 0.0, (0.46672, 1.85521)),
        (9, 0.0038439, (0.56763, 1.62757)),
    ],
)
def test_a_third_group_can_end_a_tie(failed, below, shapes):
    # Both fits of the golden example give 2 / 3 of the third group; with one
    # failure more or fewer the lower shape is the higher peak (the numbers
    # from 40 digits)
    start, end = 0.747813407402387, 2.31154254594973
    data = _late(*GOLDEN)
    data["x"] += [end, end]
    data["c"] += [-1, 1]
    data["n"] += [failed, 12 - failed]
    data["tl"] += [start, start]
    model, said = _fitted(sp.Weibull, data)
    np.testing.assert_allclose(_peaks(model)[:, 1], shapes, rtol=1e-3)
    assert model.other_peaks[0].below == pytest.approx(below, abs=1e-6)
    words = "equally well" if failed == 8 else "nearly as well"
    assert len(said) == 1 and words in said[0]


@pytest.mark.parametrize("options", [{}, {"solve": True}])
def test_three_equal_peaks(options):
    # The weights are the solution of the eight equations that say that the
    # scale 5 with the shapes 0.5, 1.5 and 4.5 are level and equally high
    # (docs/proofs/equal_peaks.rst, after Theorem 5)
    data = dict(
        x=[5, 5, 5, 13, 2, 4, 4, 5, 6],
        c=[-1, -1, -1, -1, 1, 1, 1, 1, 1],
        tl=[0.0, 0, 0, 8, 0, 0, 1, 3, 3],
        tr=[8, 13, inf, inf, inf, inf, inf, 13, 13],
        w=[
            30.0482819632,
            174.664913893,
            294.372269445,
            37.9367524812,
            28.421695989,
            166.400050779,
            100.833891624,
            134.623075433,
            32.6990683939,
        ],
    )
    model, said = _fitted(sp.Weibull, data, **options)
    assert model.maximum == "verified"
    np.testing.assert_allclose(
        _peaks(model), [[5, 0.5], [5, 1.5], [5, 4.5]], rtol=1e-3
    )
    assert [one.below for one in model.other_peaks] == pytest.approx(
        [0, 0], abs=1e-6
    )
    said = [one for one in said if "Weibull parameters" in one]
    assert len(said) == 1
    assert said[0].startswith("3 sets of Weibull parameters fit the data")
    assert "equally well" in said[0] and "that are as high" in said[0]


@pytest.mark.parametrize("options", [{}, {"solve": True}])
def test_a_hump_without_a_best_scale_is_no_peak(options):
    # At the shapes 0.2, 0.4343, 0.7, 7 and 100 the highest log-likelihood is
    # low, high, low, high and low, but at 0.4343 no scale has it
    data = dict(x=[1.0, 1.2], c=[0, 1], n=[10, 10], tr=[10.0, inf])
    model, said = _fitted(sp.Weibull, data, **options)
    assert model.other_peaks == [] and said == []
    np.testing.assert_allclose(model.params, [1.2428, 7.0121], rtol=1e-3)
    count = model.solution.count_optima()
    assert (count.number, count.how) == (1, "exactly")


def test_a_near_tie_is_still_the_better_and_the_lower():
    data = dict(x=[1.0, 100.0], n=[1, 40], tl=[0.0, 64.0], tr=[inf, 134.0])
    model, said = _fitted(sp.Weibull, data)
    assert model.params[1] == pytest.approx(7.9685, abs=1e-3)
    assert model.other_peaks[0].below == pytest.approx(0.2291, abs=1e-3)
    assert "nearly as well. The fit is the better" in said[0]


@pytest.mark.parametrize("off", [-1e-8, 0.0, 1e-8])
def test_a_tie_by_coincidence(off):
    # The two are level at a window that ends at 133.4426453720186 and only
    # there; a search ends within a millionth of its own peak
    end = 133.4426453720186 + off
    data = dict(x=[1.0, 100.0], n=[1, 40], tl=[0.0, 64.0], tr=[inf, end])
    model, said = _fitted(sp.Weibull, data)
    np.testing.assert_allclose(
        _peaks(model), [[150.09, 0.35508], [99.332, 7.9663]], rtol=1e-3
    )
    assert len(said) == 1 and "equally well" in said[0]


def test_how_far_below():
    assert how_far_below(-20.0, -20.5) == 0.5
    assert how_far_below(-20.0, -20.0 + 1e-9) == 0.0
    # Better than the fit, and by more than a search leaves
    assert how_far_below(-20.0, -19.9) is None

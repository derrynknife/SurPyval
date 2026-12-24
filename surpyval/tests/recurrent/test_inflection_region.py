"""The likelihood-ratio bounds of an ``InflectionS``, worked out over the whole
of its region, and its fit at the highest peak
(``surpyval/recurrent/parametric/_inflection_region.py``, #2043)."""

import warnings

import numpy as np
import pytest

from surpyval.recurrent import InflectionS
from surpyval.recurrent.parametric._inflection_region import InflectionRegion
from surpyval.utils.warnings import ignoring_warnings

END = 60.0

#: Sets of systems observed to 60. The reference pairs, at 95%, are the
#: extremes over a likelihood of its own (its curve in terms of ``b`` and
#: ``(1 + psi) / b``, with the amplitude in closed form), searched for from
#: many places on a grid.
A = [
    [2.337, 3.774, 11.163, 14.102, 14.983, 36.556, 38.061, 38.783, 48.735]
    + [53.966, 58.084],
    [4.506, 4.941, 5.028, 13.168, 17.794, 19.61, 23.532, 25.823, 29.188]
    + [29.708, 38.486, 39.498, 56.133, 59.273],
]
B = [[3.572, 6.464, 21.494, 22.733, 58.002, 58.39], [9.455, 19.333, 38.666]]
C = [
    [0.192, 1.58, 12.265, 25.251],
    [0.383, 0.956, 5.774, 14.758, 19.506, 52.75],
    [7.255, 11.878, 14.611, 16.076, 18.139, 18.168, 33.484, 39.968, 56.854],
]
D = [
    [3.291, 3.592, 4.862, 9.177, 12.854, 13.506, 22.766, 26.309, 30.001]
    + [32.802, 36.715, 42.055, 50.436],
    [1.66, 3.297, 10.604, 24.307, 24.315, 50.842],
]


def _fit(units, moved=None):
    """The fit, the times moved in the 14th digit by the seed ``moved``."""
    if moved is not None:
        rng = np.random.default_rng(moved)
        units = [
            [float(v * (1 + 1e-14 * rng.uniform(-1, 1))) for v in unit]
            for unit in units
        ]
    with ignoring_warnings():  # (that a best curve is at a limit, on some)
        return InflectionS.fit(
            np.concatenate([[*unit, END] for unit in units]),
            np.repeat(range(len(units)), [len(unit) + 1 for unit in units]),
            np.concatenate([[0] * len(unit) + [1] for unit in units]),
        )


def _silent(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return np.ravel(call())


def _log_likelihood(model):
    return -float(model._neg_ll(np.array(model.params)))


@pytest.mark.parametrize(
    "units, at30, rate10, at90",
    [
        # iif_cb(10) was 0.1333 to 0.4105
        (A, (4.144064, 11.188243), (0.1325796, 0.4105224), (10.14066, 27.676)),
        # cif_cb(90) was 2.6582 to 11.793, silently
        (B, (1.071282, 5.508986), (0.0327461, 0.2063547), (2.622488, 13.5719)),
        # cif_cb(30) was 2.9174 to 7.9992, silently
        (C, (2.917355, 7.724917), (0.1088358, 0.2999291), (4.21565, 10.76216)),
        # all six ends were nan
        (D, (3.913997, 10.942325), (0.1393047, 0.4303594), (6.26358, 17.1323)),
    ],
    ids="ABCD",
)
def test_the_bounds_on_a_function_reach_the_ends_of_the_region(
    units, at30, rate10, at90
):
    model = _fit(units)
    for call, pair in (
        (lambda: model.cif_cb(30.0, method="lr"), at30),
        (lambda: model.iif_cb(10.0, method="lr"), rate10),
        (lambda: model.cif_cb(90.0, method="lr"), at90),
    ):
        np.testing.assert_allclose(_silent(call), pair, rtol=1e-4)


def test_the_bounds_do_not_depend_on_the_last_digits():
    for seed in range(4):
        model = _fit(C, moved=seed)
        out = _silent(lambda: model.cif_cb(30.0, method="lr"))
        np.testing.assert_allclose(out, [2.917355, 7.724917], rtol=1e-5)


def test_the_bounds_on_a_parameter():
    # b of 0 (with psi of -1, a hyperbola) is in the region of each.
    model = _fit(C)
    for name, pair in (
        ("a", (4.292236, 18.66374)),
        ("b", (0.0, 0.09726822)),
        ("psi", (-1.0, 2.854643)),
    ):
        out = _silent(lambda: model.param_cb(name, method="lr"))
        np.testing.assert_allclose(out, pair, rtol=1e-5)
    # (a rise with no end is in this one's, so a and psi have none)
    model = _fit(B)
    assert _silent(lambda: model.param_cb("a", method="lr"))[1] == np.inf
    assert _silent(lambda: model.param_cb("psi", method="lr"))[1] == np.inf


def test_a_side_of_a_bound_alone_is_the_side_of_the_pair():
    model = _fit(D)
    pair = _silent(lambda: model.cif_cb(30.0, method="lr", alpha_ci=0.1))
    for side, end in zip(("lower", "upper"), pair):
        one = _silent(
            lambda: model.cif_cb(30.0, method="lr", alpha_ci=0.05, bound=side)
        )
        assert one[0] == pytest.approx(end, rel=1e-5)


@pytest.mark.parametrize("seed", range(4))
def test_the_fit_is_at_the_higher_peak(seed):
    # The search stopped on the level stretch next to b of 0, at "a verified
    # maximum", 0.050 and 0.080 below, on most moves in the last digits.
    model = _fit(D, moved=seed)
    np.testing.assert_allclose(model.params, [11.044, 0.034551, 0.12938], 2e-3)
    assert _log_likelihood(model) == pytest.approx(-51.515040, abs=1e-5)
    model = _fit([[0.944, 4.166, 13.446, 19.545, 27.593, 40.273]], moved=seed)
    np.testing.assert_allclose(model.params, [6.2821, 0.05643, 0.3414], 2e-3)


def test_counts_in_periods_have_the_bounds_of_their_region():
    counts = dict(c=[2] * 4, n=[9, 5, 3, 1])
    model = InflectionS.fit([[0, 10], [10, 20], [20, 30], [30, 60]], **counts)
    low, high = _silent(lambda: model.cif_cb(20.0, method="lr"))
    # each end is where the least deviance at that value is the critical one
    from scipy.optimize import minimize
    from scipy.stats import chi2

    edges = np.array([0, 10, 20, 30, 60.0])
    seen = np.array([9, 5, 3, 1.0])

    def nll(value, at):
        b, psi = np.exp(at[0]), np.expm1(at[1])
        unit = InflectionS.cif(np.append(edges, 20.0), 1.0, b, psi)
        mean = np.diff(unit[:-1]) * value / unit[-1]
        with np.errstate(all="ignore"):
            return float(np.sum(mean - seen * np.log(mean)))

    def least(value):
        starts = [(b, q) for b in (-9, -4, -2) for q in (-8, -3, 0.0, 2.0)]
        return min(
            minimize(
                lambda at: nll(value, at),
                start,
                method="Nelder-Mead",
                options={"xatol": 1e-8, "fatol": 1e-11, "maxiter": 2000},
            ).fun
            for start in starts
        )

    hat = nll(
        float(model.cif(20.0)),
        [np.log(model.params[1]), np.log1p(model.params[2])],
    )
    for end in (low, high):
        gap = 2 * (least(end) - hat)
        assert gap == pytest.approx(chi2.ppf(0.95, 1), abs=2e-3)


def test_many_failures_are_looked_over_at_fewer_times(monkeypatch):
    # 2,000 failures: the region is found with 129 times in their place, and
    # its ends with all of them, so they are the shared search's.
    rng = np.random.default_rng(3)
    true = (2500.0, 0.05, 5.0)
    top = float(InflectionS.cif(END, *true))
    times = np.sort(InflectionS.inv_cif(rng.uniform(size=2000) * top, *true))
    model = _fit([times])
    out = _silent(lambda: model.cif_cb(30.0, method="lr"))
    b = _silent(lambda: model.param_cb("b", method="lr"))
    from surpyval.recurrent.parametric import _inflection_region

    monkeypatch.setattr(
        _inflection_region,
        "InflectionRegion",
        _inflection_region.LikelihoodRegion,
    )
    again = _fit([times])
    np.testing.assert_allclose(again.cif_cb(30.0, method="lr"), out, rtol=1e-6)
    np.testing.assert_allclose(again.param_cb("b", method="lr"), b, rtol=1e-5)


def test_a_time_with_no_end_is_infinite():
    # psi has no upper end here and b has a lower one, so the rate's peak,
    # at log(psi) / b, is as late as you like. It came out as 23,552.6, where
    # the plane of the search stops.
    edges = [0, 5, 10, 20, 30, 45, 60]
    counts = [[0, 0, 1, 0, 9, 11], [1, 1, 1, 1, 7, 3], [0, 1, 0, 1, 2, 11]]
    model = InflectionS.fit(
        [list(pair) for pair in zip(edges[:-1], edges[1:])] * 3,
        np.repeat(range(3), 6),
        c=[2] * 18,
        n=np.concatenate(counts),
    )
    assert _silent(lambda: model.param_cb("psi", method="lr"))[1] == np.inf
    for rate in (0.05, 0.5, 5.0):
        out = _silent(lambda: model.time_to_intensity_cb(rate, method="lr"))
        assert out[1] == np.inf
    # (at a time, the rate has an end)
    assert _silent(lambda: model.iif_cb(90.0, method="lr"))[1] < 100
    # (and where psi has one, so has the time: by a grid of the region, 93.3)
    model = _fit(C)
    out = _silent(lambda: model.time_to_intensity_cb(0.05, method="lr"))
    np.testing.assert_allclose(out, [23.8785, 93.3187], rtol=1e-4)


def test_right_truncated_data_keep_the_shared_search():
    # (its amplitude has no closed form)
    from surpyval.recurrent.parametric import _bounds

    x = [2.0, 5.0, 9.0, 12.0, 20.0, 41.0]
    model = InflectionS.fit(x, [0] * 6, [0] * 6, tr=[END] * 6)
    assert not isinstance(_bounds.lr_region(model), InflectionRegion)
    assert isinstance(_bounds.lr_region(_fit(A)), InflectionRegion)

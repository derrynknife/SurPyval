"""The likelihood-ratio bounds on a function of a ``ChangePoint`` fit
(#1922), against a reference that shares no code with the package's
search.

The base curves are written out here. At a shape of the curve and a
``ratio`` the amplitude's likelihood is ``n log M - M``, so the furthest
amplitude inside the region is Lambert's function; what is left is a
function of two numbers, taken over a grid of the whole plane and then
polished by the simplex method from its best three separate points.
"""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.special import lambertw
from scipy.stats import chi2

from surpyval import recurrent
from surpyval.recurrent import ChangePoint, GoelOkumoto
from surpyval.recurrent.parametric import _bounds
from surpyval.recurrent.parametric._change_point_region import (
    ChangePointRegion,
)
from surpyval.utils.warnings import ignoring_warnings

TAU, END = 20.0, 60.0

#: (the parameters simulated from, the grid of the shape)
BASES = {
    "GoelOkumoto": ([8, 0.05], (-14, 4)),
    "YamadaDelayedS": ([8, 0.1], (-10, 4)),
    "MusaOkumoto": ([0.5, 0.2], (-14, 4)),
    "CoxLewis": ([-1.2, -0.03], (-0.5, 0.5)),
}


def _curve(base, s, u):
    """The cumulative intensity over its amplitude, and the log of its
    slope, at the times ``u`` of the model's clock and the shape ``s``."""
    if base == "GoelOkumoto":
        b = np.exp(s)
        return -np.expm1(-b * u), s - b * u
    if base == "YamadaDelayedS":
        z = np.exp(s) * u
        return -np.expm1(-z) - z * np.exp(-z), 2 * s + np.log(u) - z
    if base == "MusaOkumoto":
        z = np.exp(s) * u
        return np.log1p(z), s - np.log1p(z)
    return np.expm1(s * u) / s, s * u


def _data(base, seed):
    """One to three systems to 60, simulated from a random member of the
    family changed at 20."""
    rng = np.random.default_rng(seed)
    systems = int(rng.integers(1, 4))
    params = np.array(BASES[base][0]) * np.exp(rng.normal(0, 0.3, 2))
    ratio = np.exp(rng.normal(0, 0.7))
    truth = ChangePoint(getattr(recurrent, base), tau=TAU).from_params(
        [*params, ratio]
    )
    return truth.time_terminated_simulation_data(
        END, items=systems, random_state=seed
    )


class _Reference:
    def __init__(self, base, data):
        self.base = base
        x, c = np.asarray(data.x), np.asarray(data.c)
        self.events = x[c == 0]
        self.systems = np.unique(np.asarray(data.i)).size
        self.n = self.events.size
        self.s = np.linspace(*BASES[base][1], 362)
        self.r = np.linspace(-7, 7, 281)
        self.grid = np.meshgrid(self.s, self.r, indexing="ij")
        top = self.profile(*self.grid)[0]
        k = np.unravel_index(np.argmax(top), top.shape)
        self.best = -self._polish(
            lambda v: -self.profile(*v)[0], [self.s[k[0]], self.r[k[1]]]
        )

    @staticmethod
    def _polish(f, x):
        for _ in range(3):
            out = minimize(
                f,
                x,
                method="Nelder-Mead",
                options={"xatol": 1e-9, "fatol": 1e-12, "maxiter": 2000},
            )
            x = out.x
        return out.fun

    def at(self, t, s, r):
        clock = np.where(t > TAU, TAU + np.exp(r) * (t - TAU), t)
        return _curve(self.base, s, clock)

    def profile(self, s, r):
        s, r = np.asarray(s, dtype=float), np.asarray(r, dtype=float)
        t = self.events.reshape((-1,) + (1,) * s.ndim)
        mean = self.systems * self.at(END, s, r)[0]
        late = np.sum(self.events > TAU)
        ll = np.sum(self.at(t, s, r)[1], axis=0) + late * r
        return self.n * np.log(self.n / mean) - self.n + ll, mean

    def bound(self, f, alpha_ci, sign):
        crit = chi2.isf(alpha_ci, 1)

        def out(s, r):
            top, mean = self.profile(s, r)
            left = crit - 2 * (self.best - top)
            w = -np.exp(-1 - np.maximum(left, 0) / (2 * self.n))
            root = -lambertw(w, -1 if sign > 0 else 0).real
            value = sign * np.log(self.n / mean * root * f(self, s, r))
            return np.where((left >= 0) & np.isfinite(value), value, -np.inf)

        values = out(*self.grid)
        starts = []
        for k in np.argsort(-values, axis=None)[:4000]:
            at = np.array(np.unravel_index(k, values.shape))
            if all(np.max(np.abs(at - other)) > 6 for other in starts):
                starts.append(at)
        found = [
            self._polish(lambda v: -out(*v), [self.s[i], self.r[j]])
            for i, j in starts[:3]
        ]
        return float(np.exp(-sign * min(found)))


def _gained(ref, s, r):
    return ref.at(80.0, s, r)[0] - ref.at(END, s, r)[0]


def _intensity(t):
    return lambda ref, s, r: np.exp(ref.at(t, s, r)[1] + r * (t > TAU))


#: What is bounded: the package's call, and the function over its
#: amplitude.
WHAT = {
    "gained": (lambda m, **k: m.expected_events_cb(60, 80, **k), _gained),
    "iif(10)": (lambda m, **k: m.iif_cb(10.0, **k), _intensity(10.0)),
    "iif(55)": (lambda m, **k: m.iif_cb(55.0, **k), _intensity(55.0)),
}

#: base, seed, function, level: one end of each was short up to 0.34 (what
#: was returned, for what the region reaches)
CASES = [
    ("GoelOkumoto", 1, "gained", 0.01),  # upper 1.118 for 1.659
    ("GoelOkumoto", 1, "iif(10)", 0.01),  # upper 0.545 for 0.558, silent
    ("GoelOkumoto", 3, "iif(55)", 0.2),  # upper 0.0388 for 0.0411
    ("GoelOkumoto", 11, "gained", 0.01),  # lower 0.00671 for 0.00365
    ("GoelOkumoto", 16, "iif(10)", 0.05),  # upper 0.461 for 0.502, silent
    ("YamadaDelayedS", 11, "iif(55)", 0.05),  # lower 0.00143 for 0.00023
    ("MusaOkumoto", 5, "gained", 0.2),  # upper 2.727 for 2.998
    ("CoxLewis", 6, "iif(55)", 0.05),  # upper 0.0707 for 0.0926
]


@pytest.mark.parametrize("base, seed, what, alpha_ci", CASES)
def test_bounds_on_a_function_are_the_regions_extremes(
    base, seed, what, alpha_ci
):
    data = _data(base, seed)
    model = ChangePoint(getattr(recurrent, base), tau=TAU).fit(
        data.x, i=data.i, c=data.c
    )
    call, f = WHAT[what]
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        found = np.ravel(call(model, method="lr", alpha_ci=alpha_ci))
    with np.errstate(all="ignore"):
        ref = _Reference(base, data)
        for value, sign in zip(found, (-1, 1)):
            assert value == pytest.approx(
                ref.bound(f, alpha_ci, sign), rel=1e-5
            )


@pytest.mark.parametrize(
    "base",
    "GoelOkumoto YamadaDelayedS InflectionS HPP Duane CrowAMSAA CoxLewis "
    "MusaOkumoto RayleighDefects".split(),
)
@pytest.mark.parametrize("counts", [False, True])
def test_the_likelihood_over_the_amplitude_is_the_models(base, counts):
    # ``_OverAmplitude`` at a shape away from the fit: the model's own
    # likelihood there, less on either side of it, with the cumulative
    # intensity a multiple of what it was.
    if counts:
        ends = [0, 10, 20, 30, 40, 60]
        rows = {"x": list(zip(ends[:-1], ends[1:])), "n": [8, 6, 7, 3, 0]}
        rows["c"] = [2] * 5
    else:
        data = _data("GoelOkumoto", 0)
        rows = {"x": data.x, "i": data.i, "c": data.c}
    model = ChangePoint(getattr(recurrent, base), tau=TAU).fit(**rows)
    region = _bounds.lr_region(model)
    assert type(region) is ChangePointRegion
    theta = region.params.copy()
    theta[region._shape()] *= 1.13
    nll, c = region._amplitude.top(theta)

    def scaled(by):
        return np.array(region._scaling[1](theta, by), dtype=float)

    assert nll == pytest.approx(region.neg_ll(scaled(c)), rel=1e-12)
    assert region.neg_ll(scaled(1.01 * c)) > nll
    assert region.neg_ll(scaled(0.99 * c)) > nll
    assert model.dist.cif(33.0, *scaled(c)) == pytest.approx(
        c * model.dist.cif(33.0, *theta), rel=1e-12
    )


def test_right_truncated_data_warn_that_the_bound_can_be_short():
    # The amplitude has no closed form there, so the shared search is
    # alone, and says so once a call; the other methods do not.
    data = _data("GoelOkumoto", 0)
    model = ChangePoint(GoelOkumoto, tau=TAU).fit(
        data.x, i=data.i, c=data.c, tr=70.0
    )
    with pytest.warns(RuntimeWarning, match="can stop short") as caught:
        model.iif_cb([10.0, 55.0], method="lr")
    assert sum("can stop short" in str(w.message) for w in caught) == 1
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model.iif_cb([10.0, 55.0])


def _of(base, tau, events, ends, tl=None):
    """The fit to the systems' failure times, each watched to its end."""
    x = np.concatenate([np.r_[e, t] for e, t in zip(events, ends)])
    i = np.concatenate([[k] * (len(e) + 1) for k, e in enumerate(events)])
    c = np.concatenate([np.r_[np.zeros(len(e)), 1] for e in events])
    kwargs = {} if tl is None else {"tl": np.array(tl)[i]}
    return ChangePoint(getattr(recurrent, base), tau=tau).fit(
        x, i=i, c=c.astype(int), **kwargs
    )


def _silent(call):
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        return call()


def test_a_narrow_valley_is_followed_to_its_end():
    # Upper 19.975 up to 0.34, silently: the region at 99% is a valley a
    # hundredth as wide as it is long.
    model = _of(
        "CoxLewis",
        34.0,
        [
            [10.35, 33.09, 36.57, 36.79, 40.19, 41.0, 45.03, 48.79, 52.23]
            + [55.52, 58.08],
            [20.87, 32.78, 33.1, 34.99, 36.08, 37.44, 39.72, 40.09, 44.39]
            + [49.05, 53.03, 55.07, 55.62, 56.8, 59.58, 62.78, 64.15, 64.41]
            + [66.2, 66.96, 67.43],
        ],
        [60.0, 67.76],
    )
    out = _silent(lambda: model.cif_cb(60.0, method="lr", alpha_ci=0.01))
    assert np.ravel(out)[1] == pytest.approx(20.292, abs=1e-3)


def test_left_truncated_ends_past_a_rise_in_the_deviance():
    # Upper 4.875 and lower 0.0403 up to 0.34, silently.
    model = _of(
        "CoxLewis",
        41.6,
        [
            [9.17, 11.2, 12.31, 13.44, 29.0, 30.73, 31.89, 34.66, 42.56]
            + [45.46, 46.9],
            [10.42, 10.74, 12.95, 23.02, 29.82, 30.52, 34.5, 38.25, 39.17]
            + [40.09],
        ],
        [60.0, 55.2],
        tl=[4.94, 8.76],
    )
    ask = {"method": "lr", "alpha_ci": 0.2}
    upper = np.ravel(_silent(lambda: model.cif_cb(10.0, **ask)))[1]
    assert upper == pytest.approx(5.7525, abs=1e-3)
    lower = np.ravel(_silent(lambda: model.iif_cb(55.0, **ask)))[0]
    assert lower == pytest.approx(0.00559, abs=2e-5)


def test_no_end_is_nearer_than_the_shared_searchs():
    # A search over the shape alone gave 15.4597 for this upper bound.
    edges = [0, 15, 30, 32.1, 45, 60]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ChangePoint(GoelOkumoto, tau=32.1).fit(
            [list(pair) for pair in zip(edges[:-1], edges[1:])],
            c=[2] * 5,
            n=[14, 7, 0, 2, 0],
        )
    for alpha_ci, upper in ((0.2, 15.9719), (0.05, 18.7213)):
        out = model.cif_cb(10.0, method="lr", alpha_ci=alpha_ci)
        assert np.ravel(out)[1] == pytest.approx(upper, abs=1e-3)


def test_a_shape_that_is_flat_over_the_data_is_passed_over():
    # It raised ZeroDivisionError in the search over the shape.
    model = _of(
        "InflectionS",
        25.7,
        [
            [7.45, 23.99, 26.91, 27.62, 33.81, 40.78, 58.17],
            [7.3, 10.34, 15.34, 26.31, 31.43, 34.81, 47.5, 53.88],
            [33.35, 40.92, 46.75, 47.32],
        ],
        [60.0, 60.83, 47.85],
    )
    with ignoring_warnings():  # (that an end is not confirmed, on some)
        out = np.ravel(model.iif_cb(10.0, method="lr"))
    # (the ends are at b = 0, where the curve is a x / (k + x), worked out
    # apart: 0.0233789 and 0.1438130)
    np.testing.assert_allclose(out, [0.0233789, 0.1438130], rtol=1e-4)


@pytest.mark.parametrize("seed", range(4))
def test_a_flat_shape_has_its_bounds_whatever_the_last_digits(seed):
    # The same data with the times moved in the 14th digit: the fit stops
    # elsewhere on the flat stretch, and the bounds were nan more often than
    # not (70 of 120 such samples), or wrong (0.184 for the upper).
    rng = np.random.default_rng(seed)
    units = [
        [7.45, 23.99, 26.91, 27.62, 33.81, 40.78, 58.17],
        [7.3, 10.34, 15.34, 26.31, 31.43, 34.81, 47.5, 53.88],
        [33.35, 40.92, 46.75, 47.32],
    ]
    moved = [
        [float(v * (1 + 1e-14 * rng.uniform(-1, 1))) for v in unit]
        for unit in units
    ]
    model = _of("InflectionS", 25.7, moved, [60.0, 60.83, 47.85])
    with ignoring_warnings():  # (that an end is not confirmed, on some)
        out = np.ravel(model.iif_cb(10.0, method="lr"))
    np.testing.assert_allclose(out, [0.0233789, 0.1438130], rtol=1e-4)


def test_an_inflection_s_curve_keeps_its_digits_next_to_a_hyperbola():
    # b to 0 and psi to -1 with (1 + psi) / b = k: the curve is
    # a x / (k + x). A difference of two near numbers lost nine of its
    # digits here.
    from surpyval.recurrent import InflectionS

    # (1 + psi a power of 2, so that psi itself has no rounding)
    a, k, rest = 15.0, 250.0, 2.0**-32
    x = np.array([1.0, 10.0, 60.0])
    params = (a, rest / k, rest - 1.0)
    hyperbola = a * x / (k + x)
    np.testing.assert_allclose(
        InflectionS.cif(x, *params), hyperbola, rtol=1e-9
    )
    rate = a * k / (k + x) ** 2
    np.testing.assert_allclose(InflectionS.iif(x, *params), rate, rtol=1e-9)
    np.testing.assert_allclose(
        InflectionS.log_iif(x, *params), np.log(rate), rtol=1e-9
    )


def test_a_time_the_data_do_not_bound_stays_infinite():
    # A constant rate, which never comes down to the target, is in the
    # region.
    model = _of(
        "GoelOkumoto",
        29.0,
        [
            [1.64, 5.5, 5.69, 8.51, 13.07, 20.96, 21.18, 23.52, 39.63]
            + [39.85, 40.69],
            [4.66, 8.46, 12.55, 14.1, 16.13, 23.81],
        ],
        [60.0, 62.55],
    )
    upper = _silent(
        lambda: model.time_to_intensity_cb(0.03, method="lr", bound="upper")
    )
    assert np.isinf(upper)


def test_a_base_model_of_the_users_own_says_what_it_is():
    class Own(type(GoelOkumoto)):
        def cif(self, x, *params):
            return 1.0 * super().cif(x, *params)

    data = _data("GoelOkumoto", 0)
    model = ChangePoint(Own(), tau=TAU).fit(data.x, i=data.i, c=data.c)
    with pytest.warns(RuntimeWarning, match="a base model of its own"):
        model.iif_cb(10.0, method="lr")


def test_a_power_law_with_no_end_warns():
    # Left-truncated failures: the deviance of a shape of 0 is under the
    # critical value, and the count to a time has no upper end. The
    # bound was a number, with no warning.
    data = _left_truncated()
    model = ChangePoint(recurrent.CrowAMSAA, tau=38.4).fit(**data)
    region = _bounds.lr_region(model)
    levels = np.array([0.5, 0.2, 0.05, 0.01])
    runs_off = [region.runs_off(chi2.isf(a, 1)) is not None for a in levels]
    assert runs_off[-1] and not region.runs_off(1e-3)
    for alpha_ci, off in zip(levels, runs_off):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            model.cif_cb([10.0, 60.0], method="lr", alpha_ci=alpha_ci)
        told = ["a power law of shape 0" in str(w.message) for w in caught]
        assert sum(told) == int(off)
    # (complete data rule the limit out)
    full = _data("GoelOkumoto", 0)
    model = ChangePoint(recurrent.CrowAMSAA, tau=TAU).fit(
        full.x, i=full.i, c=full.c
    )
    assert _bounds.lr_region(model).runs_off(chi2.isf(0.01, 1)) is None


def _left_truncated():
    events = [
        [9.973, 28.746, 35.529, 35.713, 38.962, 39.871, 40.009, 42.763]
        + [44.896, 46.418, 47.402, 47.846, 58.044],
        [8.819, 24.65, 32.068, 32.075, 38.705, 44.073, 44.874, 52.319]
        + [54.026],
    ]
    i = np.repeat([0, 1], [14, 10])
    c = np.concatenate([np.r_[np.zeros(len(e)), 1] for e in events])
    return {
        "x": np.concatenate([np.r_[e, 60.0] for e in events]),
        "i": i,
        "c": c.astype(int),
        "tl": np.array([6.93, 4.4])[i],
    }


def test_an_estimate_that_ran_off_is_not_the_end_of_the_path():
    # Musa-Okumoto, its first rate at 1.7e13: the likelihood is flat for 25
    # in its logarithm, and the region's end is past that. The 95% upper
    # bound was 0.1225, silently.
    x = [4.432, 6.147, 6.379, 7.119, 7.654, 7.841, 12.837, 22.348, 25.303]
    x += [25.875, 51.682, 60.0]
    model = ChangePoint(recurrent.MusaOkumoto, tau=18.8).fit(
        x, i=[0] * 12, c=[0] * 11 + [1], tl=[3.51] * 12
    )
    out = model.iif_cb(55.0, method="lr")
    assert np.ravel(out)[1] == pytest.approx(0.14063, abs=1e-4)


def test_a_second_place_past_a_flat_stretch_is_found():
    # Rayleigh, with a scale at which the curve is a power law: the
    # likelihood is flat from there on. The lower bound was 0.27039,
    # silently.
    events = [[1.93, 16.39, 25.0, 30.55, 34.5, 45.47]]
    model = _of("RayleighDefects", 39.4, events, [60.0])
    ask = {"method": "lr", "alpha_ci": 0.2}
    out = np.ravel(_silent(lambda: model.cif_cb(10.0, **ask)))
    np.testing.assert_allclose(out, [0.2589373, 1.2402625], rtol=1e-5)


def test_an_interval_about_an_estimate_that_ran_off_holds_it():
    # Musa-Okumoto, its first rate at 5.8e12: the shared search gives an
    # upper end below the estimate, and each interval was 0 to 0, silently.
    model = _of(
        "MusaOkumoto",
        33.1,
        [
            [3.41, 6.06, 9.8, 15.66, 33.02, 36.12, 53.59, 54.57],
            [12.84, 17.33, 36.77, 39.17],
        ],
        [60.0, 60.0],
        tl=[3.25, 10.37],
    )
    with pytest.warns(RuntimeWarning, match="not confirmed"):
        out = np.ravel(model.iif_cb(55.0, method="lr"))
    assert 0 < out[0] < model.iif(55.0) < out[1]
    assert out[1] == pytest.approx(0.1213196, rel=1e-4)


def test_a_fit_below_the_maximum_does_not_widen_the_interval():
    # The fit is at the lower of two maxima. The failures from 0 to 60 of
    # one system, 17, bound the count to 60 whatever the curve, by the roots
    # of 17 log M - M.
    edges = [0.0, 15.0, 21.2, 30.0, 45.0, 60.0]
    model = ChangePoint(recurrent.CoxLewis, tau=21.2).fit(
        [list(pair) for pair in zip(edges[:-1], edges[1:])],
        c=[2] * 5,
        n=[5, 6, 4, 1, 1],
    )
    out = np.ravel(model.cif_cb(60.0, method="lr", alpha_ci=0.2))
    w = -np.exp(-1.0 - chi2.isf(0.2, 1) / 34.0)
    ends = -17.0 * lambertw(w, [0, -1]).real
    np.testing.assert_allclose(out, ends, rtol=1e-6)


def test_a_lost_lower_end_asked_for_alone_warns():
    # Musa-Okumoto, its first rate at 4e12 or more: the upper end is on the
    # wrong side of the estimate, but a lower end asked for alone was 0,
    # silently. By a separate likelihood it is 0.10739.
    model = _of(
        "MusaOkumoto",
        25.7,
        [
            [8.19, 11.42, 23.67],
            [8.93, 12.09, 15.45, 28.17, 39.79],
            [11.83, 13.8],
        ],
        [60.0, 49.834, 59.025],
        tl=[5.408, 8.037, 9.353],
    )
    with pytest.warns(RuntimeWarning, match="not confirmed"):
        low = model.iif_cb(10.0, method="lr", alpha_ci=0.05, bound="lower")
    assert low == pytest.approx(0.10739, rel=1e-3)


def test_a_curve_that_overflows_does_not_end_the_search():
    # Inflection S-shaped, its psi at 1e11 or more. At a psi of 1e154 the
    # intensity overflows to 0, and the search for the lower end stopped
    # there: it was 0.0251 at 95% and 0.0140 at 99%, silently. The values
    # are from a separate likelihood, the intensity held and the rest
    # refitted.
    model = _of(
        "InflectionS",
        29.5,
        [[4.68, 12.7, 18.56, 22.88, 27.36, 33.45, 49.13, 54.44]],
        [60.0],
        tl=[2.05596314209338],
    )
    for alpha_ci, end in ((0.05, 0.01304), (0.01, 0.004965)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            out = np.ravel(model.iif_cb(55.0, method="lr", alpha_ci=alpha_ci))
        assert out[0] == pytest.approx(end, rel=2e-3)


def test_a_rise_with_no_end_is_followed_to_its_limit():
    # The data above. The search for the fit could stop on the slope towards
    # a psi of infinity, at a psi of 3,000 on some processors, 5e-6 of
    # log-likelihood short, and the shared search then found nothing: nan,
    # or bounds said not to be confirmed. At a psi of 1e154 the intensity
    # overflowed, and read as a function with no end. Moved in the last
    # digits, the times give either on any processor.
    unit = [4.68, 12.7, 18.56, 22.88, 27.36, 33.45, 49.13, 54.44]
    for seed in range(2):
        moves = np.random.default_rng(seed).uniform(-1e-14, 1e-14, 8)
        times = [float(v * (1 + d)) for v, d in zip(unit, moves)]
        model = _of("InflectionS", 29.5, [times], [60.0], tl=[2.056])
        assert model.params[2] > 1e4
        out = _silent(lambda: model.iif_cb(55.0, method="lr"))
        np.testing.assert_allclose(
            np.ravel(out), [0.0130394, 0.3157725], rtol=1e-3
        )


def test_an_end_at_a_constant_rate_is_found_from_a_rise():
    # The fit is next to a rise with no end (psi of 1e8), and the lower end
    # is at b of 0 and a constant rate that changes at tau. The paths from
    # the fit reached it from one place they started at and not from
    # another: 0.05981, with no warning. The ends are those of a separate
    # search from many places.
    times = [0.24, 1.43, 12.43, 50.79, 51.48, 55.04, 58.13, 59.24]
    model = _of("InflectionS", 25.0, [times], [60.0])
    out = _silent(lambda: model.iif_cb(55.0, method="lr"))
    np.testing.assert_allclose(np.ravel(out), [0.058030, 0.544042], rtol=1e-4)


def test_an_intensity_at_a_huge_psi_does_not_overflow():
    # (the curve is then a rise with no end, a b exp(b x) (1 + psi) / psi^2
    # for a and psi large together)
    big = recurrent.InflectionS.iif(55.0, 1e200, 0.05, 1e200)
    small = recurrent.InflectionS.iif(55.0, 1e12, 0.05, 1e12)
    assert big == pytest.approx(small, rel=1e-9)


def test_a_shape_so_steep_that_the_count_underflows_is_passed_over():
    # At a shape of 3,000 the expected count is less than a double can say
    # in full, and the best likelihood read as infinite: every bound raised
    # "list index out of range".
    events = [[10.23, 49.34, 50.9, 51.88, 54.15, 54.45]]
    model = _of("CrowAMSAA", 22.5, events, [60.0])
    region = _bounds.lr_region(model)
    assert region._least_nll() == pytest.approx(-model.log_likelihood)
    out = np.ravel(_silent(lambda: model.cif_cb(10.0, method="lr")))
    assert 0 < out[0] < float(model.cif(10.0)) < out[1] < 3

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

#: base, seed, function, level: one end of each was short up to 0.35 (what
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

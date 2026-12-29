"""The likelihood-ratio ends of ``induced_cb`` beside the conditions that hold
at an end: the deviance at its critical value, and its slope along that of the
bounded function."""

import warnings

import numpy as np
import pytest
from scipy.optimize import fsolve
from scipy.stats import chi2, norm

from surpyval.degradation import DegradationAnalysis
from surpyval.degradation import _induced_lr as induced
from surpyval.degradation._induced_lr import InducedFit


def _readings(noise):
    """Eight units read ten times (as ``small_noise`` of test_induced_cb)."""
    rng = np.random.default_rng(1)
    x = np.tile(np.arange(100.0, 1100.0, 100.0), 8)
    i = np.repeat(np.arange(8), 10)
    a = np.repeat(rng.normal(10.0, 3.0, 8), 10)
    b = np.repeat(rng.normal(0.3, 0.05, 8), 10)
    return x, a + b * x + rng.normal(0, noise, x.size), i


@pytest.mark.parametrize("noise", [3.0, 1e-3])
def test_an_end_is_where_its_conditions_hold(monkeypatch, noise):
    # With little noise the ends were up to 2e-6 short.
    kept = []
    region = InducedFit.region

    def keep(self):
        kept.append(self)
        return region(self)

    monkeypatch.setattr(InducedFit, "region", keep)
    x, y, i = _readings(noise)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DegradationAnalysis.fit(x, y, i, threshold=450.0)
        found = norm.ppf(model.induced_cb(1200.0, on="ff"))
    fit = kept[-1]
    row = fit.design_at(np.array([1200.0]))[0]
    best, at_best = fit.neg_ll(fit.theta), fit.theta
    S = np.linalg.cholesky(np.linalg.inv(fit._hessian(at_best)))
    half = chi2.ppf(0.95, 1) / 2

    def z(w):
        return fit.z(at_best + S @ w, row[None, :])[0]

    def slope(w):
        steps = 1e-5 * np.eye(w.size)
        return np.array([(z(w + e) - z(w - e)) / 2e-5 for e in steps])

    for way, end in zip((-1.0, 1.0), found):

        def conditions(v, way=way):
            theta = at_best + S @ v[:-1]
            gap = S.T @ fit.neg_ll_grad(theta) - v[-1] * way * slope(v[:-1])
            return np.append(gap, fit.neg_ll(theta) - best - half)

        out = way * slope(np.zeros(at_best.size))
        for share in (0.25, 0.5, 0.75, 1.0):
            # (out along the way there, a shorter one first)
            if share == 0.25:
                w = out / np.linalg.norm(out) * np.sqrt(2 * half) * share
            else:
                w = w * share / (share - 0.25)
            target, half = half, half * share**2
            m = np.linalg.norm(w) / np.linalg.norm(slope(w))
            v, info, _, _ = fsolve(
                conditions, np.append(w, m), full_output=True, xtol=1e-12
            )
            assert np.max(np.abs(info["fvec"])) < 1e-8
            w, half = v[:-1], target
        assert end == pytest.approx(z(w), abs=2e-7)


@pytest.mark.parametrize(
    "seed, noise, age, level",
    [
        # (few readings a unit, Sigma singular at the fit: 4.6e-6 and 8e-6
        # short, and a climb without a new scale at each place 4e-7)
        ([281228, 91, 3], 0.1924, 900.0, 0.05),
        ([281228, 91, 39], 0.0554, 1500.0, 0.05),
    ],
)
def test_no_place_climbed_to_from_elsewhere_is_further_out(
    seed, noise, age, level
):
    """Beside climbs from ten places about the fit, each kept to the
    region."""
    rng = np.random.default_rng(seed)
    for sizes in ([4, 8, 15], [3, 6, 12]):
        rng.choice(sizes)
    rng.uniform()
    x = np.tile(np.linspace(1, 10, 3) * 100, 8)
    i = np.repeat(np.arange(8), 3)
    a = np.repeat(rng.normal(10, 3, 8), 3)
    b = np.repeat(np.maximum(rng.normal(0.3, 0.05, 8), 0.05), 3)
    y = a + b * x + 2e-4 * x * x + rng.normal(0, noise, x.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DegradationAnalysis.fit(
            x, y, i, threshold=1.5 * np.quantile(y, 0.97), path="quadratic"
        )
        found = norm.ppf(model.induced_cb(age, on="ff", alpha_ci=level))
        fit = InducedFit.of(model)
    row = fit.design_at(np.array([age]))[0]
    half = chi2.ppf(1 - level, 1) / 2
    scale = induced._steps_of(fit._hessian(fit.theta))
    places = np.random.default_rng(2521).normal(size=(10, fit.theta.size))
    for way, end in zip((-1.0, 1.0), found):
        for place in places:
            inner = np.arctan(fit.z(fit.theta, row[None, :])[0])
            start = fit.theta + 0.5 * scale @ place
            other = induced._finished(fit, row, inner, way, half, start)
            assert way * (np.tan(other) - end) < 1e-8


@pytest.mark.parametrize("end", [np.nan, np.pi / 2, -np.pi / 2])
def test_an_end_not_found_or_open_is_left(end):
    assert induced._finished(None, None, end, 1.0, 1.0) is end


def test_the_slope_of_the_bounded_function():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        x, y, i = _readings(3.0)
        fit = InducedFit.of(DegradationAnalysis.fit(x, y, i, threshold=450.0))
    row, at = fit.design_at(np.array([1200.0]))[0], 1.1 * fit.theta
    h = 1e-6 * np.maximum(1.0, np.abs(at))
    want = [
        np.diff([np.arctan(fit.z(at + v, row[None])[0]) for v in (-e, e)])[0]
        / (2 * size)
        for e, size in zip(np.diag(h), h)
    ]
    np.testing.assert_allclose(
        fit.arctan_z_grad(at, row), want, rtol=1e-6, atol=1e-9
    )


def test_one_question_has_one_answer(monkeypatch):
    """Asked again, in another order, and with the search's answer given to
    it from a call before: to the last bit. One age alone and beside others:
    but for the rounding of matrix products of another shape."""
    x, y, i = _readings(3.0)
    model = DegradationAnalysis.fit(x, y, i, threshold=450.0)
    ages = [300.0, 1000.0, 1200.0]

    def ask(on, bound="two-sided", at=ages):
        return model.induced_cb(at, on=on, bound=bound).tolist()

    both, survival = ask("ff"), ask("sf")
    lower = ask("ff", "lower")
    assert ask("sf") == survival
    assert ask("ff", "lower") == lower
    assert ask("ff") == both
    for k in (2, 0, 1):
        alone = ask("ff", at=ages[k : k + 1])
        np.testing.assert_allclose(alone, both[k : k + 1], rtol=1e-9)
    # (the search says what it said, and looks at nothing)
    answers = []
    search = induced.profile_bounds

    def keep(*args, **kwargs):
        answers.append(search(*args, **kwargs))
        return answers[-1]

    monkeypatch.setattr(induced, "profile_bounds", keep)
    assert ask("ff") == both
    said = iter(answers)
    monkeypatch.setattr(induced, "profile_bounds", lambda *_, **__: next(said))
    assert ask("ff") == both


def test_a_climb_is_not_held_by_a_singular_sigma():
    # Eleven units read twice, Sigma singular at the fit. From the fit alone
    # the climb stayed among the singular ones: z was -2.76796, or the right
    # one by the luck of the rounding.
    y = [27.2385, 289.2689, 40.1915, 209.718, 41.8471, 400.452, 44.5652]
    y += [238.4313, 43.3248, 384.8048, 23.4444, 139.41, 44.0403, 172.3959]
    y += [32.3672, 369.3687, -11.3732, 64.2637, 47.0337, 316.3129, 37.0049]
    y += [90.6297]
    x, i = np.tile([100.0, 1000.0], 11), np.repeat(np.arange(11), 2)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = DegradationAnalysis.fit(
            x, y, i, threshold=1.4 * np.quantile(y, 0.95)
        )
        upper = np.ravel(model.induced_cb(700.0, on="ff"))[1]
    fit = InducedFit.of(model)
    assert fit.on_boundary()
    # (by a likelihood written apart, from 60 places)
    assert norm.ppf(upper) == pytest.approx(-2.758926, abs=1e-6)


def _quiet():
    """Twelve units read eight times, with a noise of 0.0006 on readings of up
    to 300."""
    g = np.random.default_rng([721, 2812])
    g.integers(4, 13), g.integers(2, 9), g.random()
    noise = 10 ** g.uniform(-3.5, 1.3)
    slopes, starts = g.choice([0.0, 0.01, 0.05, 0.15]), g.choice([0, 0.5, 3.0])
    x, i = np.tile(np.linspace(1, 10, 8) * 100, 12), np.repeat(range(12), 8)
    a = np.repeat(g.normal(10, starts, 12), 8)
    b = np.repeat(np.maximum(g.normal(0.3, slopes, 12), 0.03), 8)
    y = a + b * x + g.normal(0, noise, x.size)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return DegradationAnalysis.fit(
            x, y, i, threshold=1.4 * np.quantile(y, 0.95)
        )


def test_the_climbs_arrive_with_quiet_readings():
    # The likelihood is lost to 7e-5 of itself there, and the climbs stalled:
    # z of -5.3123, and -5.2958 from the points the search had looked at.
    model = _quiet()
    upper = np.ravel(model.induced_cb(300.0, on="ff", alpha_ci=0.01))[1]
    assert norm.ppf(upper) == pytest.approx(-5.292847, abs=1e-6)


def test_the_finer_likelihood_beside_its_digits():
    mpmath = pytest.importorskip("mpmath")
    mp, fit = mpmath.mp, InducedFit.of(_quiet())
    theta = fit.theta * np.array([1.0, 1.0, 1.1, 1.1, 0.9, 1.2])

    def exact(theta):
        m = mp.matrix([[theta[0]], [theta[1]]])
        L = mp.matrix([[theta[2], 0], [theta[3], theta[4]]])
        s, total = theta[5], mp.mpf(0)
        for R, q in zip(fit.R, fit.q):
            R = mp.matrix(R.tolist())
            d = mp.matrix(q.tolist()) - R * m
            A = R * L * L.T * R.T + s * s * mp.eye(2)
            total += mp.log(mp.det(A)) + (d.T * mp.lu_solve(A, d))[0]
        total += fit.dof * mp.log(s * s) + mp.mpf(float(fit.rss)) / (s * s)
        return (total + fit.n * mp.log(2 * mp.pi)) / 2

    with mp.workdps(60):
        at = [mp.mpf(float(v)) for v in theta]
        value, slope = fit.fine(theta)
        step = 1 / np.sqrt(np.abs(np.diag(fit._hessian(theta))))
        assert abs(value - exact(at)) < 1e-8
        for j in range(6):
            h = abs(at[j]) * mp.mpf(10) ** -20
            up, down = list(at), list(at)
            up[j], down[j] = up[j] + h, down[j] - h
            want = float((exact(up) - exact(down)) / (2 * h))
            # (over a step that the likelihood falls by about a half in: its
            # second derivative is 1e11 along some, where the rounding of the
            # place itself is in the slope)
            assert abs(slope[j] - want) * step[j] < 1e-8


def test_a_climb_stops_at_the_most_it_may_look(monkeypatch):
    model = _quiet()
    monkeypatch.setattr(induced, "_LOOKS", 500)
    with pytest.warns(RuntimeWarning, match="not confirmed"):
        stopped = norm.ppf(np.ravel(model.induced_cb(300.0, on="ff")))
    monkeypatch.undo()
    with warnings.catch_warnings():
        # (the search can say so of itself, by the number of threads)
        warnings.simplefilter("ignore")
        whole = norm.ppf(np.ravel(model.induced_cb(300.0, on="ff")))
    assert whole[0] <= stopped[0] and stopped[1] <= whole[1]


def test_a_noise_of_0_is_taken_only_where_the_likelihood_is_right():
    # (the coarser likelihood can be any number there: 1e17 likelier than the
    # fit, for a place that is not in the region at all)
    def right(theta):
        return (theta[-1] - 0.3) ** 2

    def wrong_at_0(theta):
        return -1e17 if theta[-1] == 0.0 else right(theta)

    at = np.array([1.0, 0.5])
    found = induced._with_best_noise(wrong_at_0, right, at)
    np.testing.assert_allclose(found, [1.0, 0.3], atol=1e-6)
    best = np.array([1.0, 0.3])
    assert induced._with_best_noise(wrong_at_0, right, best) is None
    # one that is right at 0 leads there
    found = induced._with_best_noise(lambda v: v[-1], lambda v: v[-1], at)
    np.testing.assert_array_equal(found, [1.0, 0.0])

"""Whether the likelihood of a gamma or Wiener process has a highest point,
and the proof that a fit is it (``degradation/_process_proof.py``), against
likelihoods written out here and searches of their own."""

import warnings

import numpy as np
import pytest
from scipy.optimize import minimize
from scipy.stats import gamma as gamma_law
from scipy.stats import norm

from surpyval.degradation import GammaProcess, WienerProcess
from surpyval.degradation import _process_proof as proof
from surpyval.degradation import _zero_proof, process_models
from surpyval.utils.no_maximum import NoFiniteMaximumError


def _log_likelihood(kind, v, dt, dy, s):
    """The log-likelihood of ``(log alpha, log beta, g)`` or ``(mu, log
    sigma, g)``, from scipy's laws."""
    tau = dt * np.exp(s @ np.asarray(v[2:]))
    if kind == "gamma":
        law = gamma_law(np.exp(v[0]) * tau, scale=np.exp(-v[1]))
    else:
        law = norm(v[0] * tau, np.exp(v[1]) * np.sqrt(tau))
    return float(np.sum(law.logpdf(dy)))


def _paths(dt, dy, Z=None):
    """Readings of one unit for each increment, from 0."""
    n = len(dt)
    x = np.column_stack([np.zeros(n), dt]).ravel()
    y = np.column_stack([np.zeros(n), dy]).ravel()
    out = {"x": x, "y": y, "i": np.repeat(np.arange(n), 2)}
    if Z is not None:
        out["Z"] = np.repeat(np.asarray(Z, dtype=float), 2, axis=0)
    return out


def _drawn(kind, q, seed, n=30, noise=0.5):
    """Increments at a few stresses, scaled as a fit scales them."""
    rng = np.random.default_rng(seed)
    s = rng.normal(size=(q + 3, q))[rng.integers(q + 3, size=n)]
    s = (s - s.mean(axis=0)) / s.std(axis=0)
    dt = rng.choice([1.0, 2.0, 5.0], n)
    tau = dt * np.exp(0.5 * s @ rng.normal(size=q))
    if kind == "gamma":
        return dt, rng.gamma(tau / noise**2, noise**2), s
    return dt, tau + noise * np.sqrt(tau) * rng.normal(size=n), s


_LIKELIHOODS = {"gamma": proof.Gamma, "wiener": proof.Wiener}


def _at_best(kind, g, dt, dy, s):
    """The likelihood's value at ``g`` with the best of the other two, and
    what it should be from scipy's laws."""
    tau = dt * np.exp(s @ g)
    likelihood = _LIKELIHOODS[kind](dt, dy, s)
    value, log_K, _ = likelihood.value(g)
    if kind == "gamma":
        alpha = np.exp(log_K) / tau.sum()
        v = np.r_[np.log(alpha), log_K - np.log(dy.sum()), g]
        return -value - np.sum(np.log(dy)), v
    mu = dy.sum() / tau.sum()
    sigma = np.sqrt(np.mean((dy - mu * tau) ** 2 / tau))
    n = len(dy)
    constant = 0.5 * np.sum(np.log(2 * np.pi * dt)) + 0.5 * n
    constant -= 0.5 * n * np.log(n)
    return -0.5 * value - constant, np.r_[mu, np.log(sigma), g]


@pytest.mark.parametrize("kind", ["gamma", "wiener"])
@pytest.mark.parametrize("q", [1, 2])
def test_the_values_are_the_likelihood_at_its_best(kind, q):
    for seed in range(5):
        dt, dy, s = _drawn(kind, q, seed)
        g = np.random.default_rng(seed).normal(size=q)
        value, v = _at_best(kind, g, dt, dy, s)
        assert value == pytest.approx(
            _log_likelihood(kind, v, dt, dy, s), abs=1e-8
        )
        for j in range(2):
            for step in (-1e-3, 1e-3):
                moved = v.copy()
                moved[j] += step
                there = _log_likelihood(kind, moved, dt, dy, s)
                assert there < value


@pytest.mark.parametrize("kind", ["gamma", "wiener"])
@pytest.mark.parametrize("q", [1, 2, 3])
@pytest.mark.parametrize("noise", [2.0, 0.5, 0.01])
def test_no_point_of_a_cell_is_below_its_floor(kind, q, noise):
    rng = np.random.default_rng(q)
    for seed in range(4):
        likelihood = _LIKELIHOODS[kind](*_drawn(kind, q, seed, noise=noise))
        # simplices of every size and shape, near the middle and far out
        size = 10.0 ** rng.uniform(-3, 1, (300, 1, 1))
        centre = rng.normal(scale=2.0, size=(300, 1, q))
        cells = centre + size * rng.normal(size=(300, q + 1, q))
        with np.errstate(all="ignore"):
            floors = likelihood.floor(cells.mean(axis=1), cells, np.inf)
            assert np.isfinite(floors).sum() > 50
            for _ in range(20):
                mix = rng.dirichlet(np.full(q + 1, 0.5), 300)
                points = np.einsum("mi,mij->mj", mix, cells)
                values = likelihood.values(points)
                known = np.isfinite(values)
                assert np.all(floors[known] <= values[known] + 1e-9)


@pytest.mark.parametrize("kind", ["gamma", "wiener"])
@pytest.mark.parametrize("q", [1, 2])
def test_nothing_is_below_the_level_outside_what_encloses_it(kind, q):
    rng = np.random.default_rng(10 + q)
    for seed in range(4):
        likelihood = _LIKELIHOODS[kind](*_drawn(kind, q, seed))
        at = proof.descend(likelihood, np.zeros(q))
        level = likelihood.value(at)[0] - 1e-6
        with np.errstate(all="ignore"):
            corners = proof._enclosed(likelihood, at, level)
            # beyond every face, by up to a hundred times the way there
            mix = rng.dirichlet(np.full(q + 1, 0.5), 2000)
            mix[np.arange(2000), rng.integers(q + 1, size=2000)] = 0.0
            mix /= mix.sum(axis=1, keepdims=True)
            on_it = mix @ corners
            out = at + (on_it - at) * 10 ** rng.uniform(0, 2, (2000, 1))
            values = likelihood.values(out)
        known = np.isfinite(values)
        assert known.sum() > 500 and np.all(values[known] >= level)


def test_a_gamma_fit_without_stress_is_proven_on_any_clock():
    rng = np.random.default_rng(3)
    for unit in (1.0, 1e-9, 1e9):
        for shape in (0.02, 1.0, 1e4, 1e9):
            dt = rng.choice([1.0, 3.0], 12)
            dy = np.maximum(rng.gamma(shape * dt, 1 / shape), 1e-250)
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model = GammaProcess.fit(
                    **_paths(dt * unit, dy), threshold=1e6
                )
            assert model.maximum == "verified", (unit, shape)
            assert model.maximum_gap <= 1e-6
            none = np.zeros((12, 0))

            def neg_ll(v):
                return -_log_likelihood("gamma", v, dt * unit, dy, none)

            at = np.log([model.alpha, model.beta])
            if shape < 1e6:  # (scipy's law has too few digits beyond)
                assert model.neg_ll() == pytest.approx(neg_ll(at), abs=1e-6)
                other = minimize(neg_ll, at + 0.3, method="Nelder-Mead")
                assert other.fun >= neg_ll(at) - 1e-6


def test_the_stress_free_gap_is_a_ceiling():
    # away from the best alpha the closed form still bounds what is above
    dt, dy = np.array([1.0, 2.0, 1.0, 4.0]), np.array([0.5, 3.0, 1.4, 2.0])
    alpha, gap = proof.gamma_rate(dt, dy)
    neg_ll = GammaProcess._profile_neg_ll(dt, dy)
    grid = alpha * np.geomspace(1e-3, 1e3, 4001)
    assert min(neg_ll(a) for a in grid) >= neg_ll(alpha) - gap


@pytest.mark.parametrize("kind", ["gamma", "wiener"])
def test_fits_with_stress_are_proven(kind):
    fitter = {"gamma": GammaProcess, "wiener": WienerProcess}[kind]
    for q in (1, 2):
        for seed in range(3):
            dt, dy, s = _drawn(kind, q, seed)
            model = fitter.fit(**_paths(dt, dy, s), threshold=1e3)
            if kind == "wiener" and q == 1:
                assert model.maximum == "verified"
            found = model.maximum_check()
            assert found.status == "proven", (q, seed)
            assert 0 <= found.gap <= 1e-6
            assert model._maximum_exists() == (True, "")
            # a search of its own, from several starts
            best = -np.inf
            rng = np.random.default_rng(seed)
            if kind == "gamma":
                fit = np.log([model.alpha, model.beta])
            else:
                fit = np.r_[model.mu, np.log(model.sigma)]
            for _ in range(4):
                res = minimize(
                    lambda v: -_log_likelihood(kind, v, dt, dy, s),
                    np.r_[fit, rng.normal(scale=2.0, size=q)],
                    method="Nelder-Mead",
                    options={"maxiter": 4000, "xatol": 1e-8, "fatol": 1e-9},
                )
                best = max(best, -res.fun)
            assert best <= -model.neg_ll() + 1e-6


#: Increments with two peaks, one stress: ``(Z, dt, dy)``.
_TWO_PEAKS = {
    "wiener": (
        [5.0, 0.0, 0.0, 1.0, 2.0],
        [2.0, 1.0, 10.0, 2.0, 10.0],
        [0.4, 0.2, 0.3, 0.6, 363.4],
    ),
    "gamma": (
        [2.0, 4.0, 3.0, 0.0],
        [1.0, 10.0, 10.0, 1.0],
        [0.3, 341.4, 17.6, 0.3],
    ),
}


@pytest.mark.parametrize("kind", ["gamma", "wiener"])
def test_of_two_peaks_the_higher_is_found_and_proven(kind):
    fitter = {"gamma": GammaProcess, "wiener": WienerProcess}[kind]
    Z, dt, dy = (np.array(v) for v in _TWO_PEAKS[kind])
    s = ((Z - Z.mean()) / Z.std())[:, None]
    likelihood = _LIKELIHOODS[kind](dt, dy, s)
    values = likelihood.values(np.linspace(-12, 12, 481)[:, None])
    inner = values[1:-1]
    low = (inner < values[:-2]) & (inner < values[2:])
    assert low.sum() == 2
    model = fitter.fit(**_paths(dt, dy, Z[:, None]), threshold=1e4)
    found = model.maximum_check()
    assert found.status == "proven"
    here = likelihood.value(model.gamma * Z.std())[0]
    assert here <= values.min() + 1e-9
    # from the other peak the proof leads to this one
    other = np.linspace(-12, 12, 481)[1:-1][low]
    ends = [proof.descend(likelihood, np.array([g])) for g in other]
    worse = max(ends, key=lambda g: likelihood.value(g)[0])
    at, gap = proof.prove(likelihood, worse)
    assert gap <= 1e-6 and likelihood.value(at)[0] <= here + 1e-6


# -- whether there is a maximum -----------------------------------------------


def _rises(kind, dt, dy, zero, delta, s, ways):
    """How much the log-likelihood of small samples rises along paths far
    out: the most over ``ways`` between two far points."""
    out = -np.inf
    for near, far in ways:
        out = max(
            out,
            _with_zeros(far, dt, dy, zero, delta, s)
            - _with_zeros(near, dt, dy, zero, delta, s),
        )
    return out


def _with_zeros(v, dt, dy, zero, delta, s):
    tau = dt * np.exp(s @ np.asarray(v[2:]))
    law = gamma_law(np.exp(v[0]) * tau, scale=np.exp(-v[1]))
    return float(
        np.sum(np.where(zero, law.logcdf(delta), 0.0))
        + np.sum(np.where(zero, 0.0, law.logpdf(np.where(zero, 1.0, dy))))
    )


def _gamma_case(dt, dy, Z=None, **kwargs):
    dt, dy = np.array(dt, dtype=float), np.array(dy, dtype=float)
    return GammaProcess.fit(**_paths(dt, dy, Z), threshold=100.0, **kwargs)


@pytest.mark.parametrize(
    "dt, dy, kwargs",
    [
        ([1, 2, 3], [0.1, 0.2, 0.3], {}),
        ([1.1], [0.7], {}),  # one increment is always on its line
        ([1, 2, 1], [0.1, 0.2, 0.0], {}),  # expected at 0.1, the resolution
        ([1, 2, 1], [0.1, 0.2, 0.0], {"resolution": 0.3}),
    ],
)
def test_noise_free_increments_are_refused(dt, dy, kwargs):
    with pytest.raises(NoFiniteMaximumError, match="noise-free"):
        _gamma_case(dt, dy, **kwargs)
    # and the likelihood does rise without end
    dt, dy = np.array(dt, dtype=float), np.array(dy)
    rate = dy.max() / dt.max()
    zero, none = dy == 0, np.zeros((len(dt), 0))
    delta = kwargs.get("resolution", 0.1)
    last = -np.inf
    for log_alpha in (4.0, 8.0, 12.0, 16.0):
        v = [log_alpha, log_alpha - np.log(rate)]
        value = _with_zeros(v, dt, dy, zero, delta, none)
        assert value > last + 1.5
        last = value


@pytest.mark.parametrize(
    "dt, dy, kwargs",
    [
        ([1, 2, 3], [0.1, 0.2, 0.31], {}),
        # noise-free, but for a zero one expected above the resolution
        ([1, 2, 2], [0.1, 0.2, 0.0], {}),
        ([1, 2, 1], [0.1, 0.2, 0.0], {"resolution": 0.05}),
    ],
)
def test_other_increments_are_fitted(dt, dy, kwargs):
    model = _gamma_case(dt, dy, **kwargs)
    dt, dy = np.array(dt, dtype=float), np.array(dy)
    delta = kwargs.get("resolution", 0.1)
    # the word says whether only an increment of 0 holds the fit
    alike = np.ptp(dy[dy > 0] / dt[dy > 0]) < 1e-12
    assert model._maximum_exists() == (True, "zero" if alike else "")
    none = np.zeros((len(dt), 0))
    here = np.log([model.alpha, model.beta])
    best = _with_zeros(here, dt, dy, dy == 0, delta, none)
    for a in np.linspace(-6, 14, 81):
        for b in np.linspace(-1, 3, 41):
            v = [a, a + b - np.log(0.1) - 1]
            there = _with_zeros(v, dt, dy, dy == 0, delta, none)
            assert not there > best + 1e-6


@pytest.mark.parametrize("fitter", [GammaProcess, WienerProcess])
def test_a_stress_at_which_nothing_moved_is_refused(fitter):
    dt = np.array([1.0, 2.0, 1.0, 2.0, 1.0, 3.0])
    dy = np.array([0.5, 1.4, 0.9, 1.5, 0.0, 0.0])
    Z = np.array([[1.0]] * 4 + [[0.0]] * 2)
    with pytest.raises(NoFiniteMaximumError, match="did not move"):
        fitter.fit(**_paths(dt, dy, Z), threshold=100.0)
    # not so where something did move there, or moved less at a third
    dy[5] = 0.2
    fitter.fit(**_paths(dt, dy, Z), threshold=100.0)


def test_the_refusal_is_true_of_increments_of_0():
    # a gauge's step of 2: a third of the increments are 0, the rest 2
    dt, dy = np.full(6, 10.0), np.array([2.0, 0, 2, 2, 0, 2])
    with pytest.raises(NoFiniteMaximumError) as refused:
        _gamma_case(dt, dy)
    said = str(refused.value)
    assert "every increment above 0 is proportional" in said
    assert "every increment is proportional" not in said
    assert "fit_bayes" in said
    with pytest.raises(NoFiniteMaximumError, match="every increment is prop"):
        _gamma_case(dt[:4], np.full(4, 2.0))


def test_noise_free_readings_on_a_stress_clock_are_refused():
    # each stress its own rate, and three stresses in line: 2, 4 and 8
    dt = np.array([1.0, 2.0, 1.0, 3.0, 1.0])
    Z = np.array([[0.0], [0.0], [1.0], [1.0], [2.0]])
    dy = dt * 0.2 * 2.0 ** Z[:, 0]
    for fitter in (GammaProcess, WienerProcess):
        with pytest.raises(NoFiniteMaximumError, match="noise-free"):
            fitter.fit(**_paths(dt, np.round(dy, 9), Z), threshold=100.0)
        # the third off the line: fitted
        off = np.round(dy, 9) + np.array([0, 0, 0, 0, 0.1])
        fitter.fit(**_paths(dt, off, Z), threshold=100.0)


def test_a_wiener_direction_needs_the_mean_below_the_moving_ones():
    # zero increments at 1 among moves at 0 and 3: the mean of all, 1.25, is
    # above the least that moved, and so it is with the signs turned
    still = np.array([False, False, True, True])
    assert proof._stops(np.array([[0.0], [3.0], [1.0], [1.0]]), still) is True
    assert proof._stops(np.array([[3.0], [3.0], [0.0], [0.0]]), still) is False
    # two stresses, found by the linear programme: along (1, 1) those that
    # moved are at 1 or above, and the mean of all just at 1, or below it
    Z = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [0.0, 0.0]])
    still = np.array([False, False, False, True, True])
    assert proof._stops(Z[:4], still[:4]) is None
    assert proof._stops(Z, still) is False


def test_a_zero_increment_far_off_costs_what_it_should():
    # exp(-1406.85275526...) and exp(-5044.89554657...) are below any double
    # (mpmath 1.4.1, 30 digits); held at the smallest one, every shape from
    # here up had the same likelihood and the fit below stopped at 4e27
    log_below = process_models._log_below
    for k, b, right in (
        (1e3, 100.0, -1406.852755266253),
        (1e4, 3000.0, -5044.895546574326),
        (5.0, 1e-70, -810.692274290698),
        (5.0, 3.0, np.log(gamma_law(5.0).cdf(3.0))),
    ):
        got = log_below(np.log(np.array([k])), np.log(b))[0]
        assert got == pytest.approx(right, abs=1e-4)
    model = _gamma_case([1, 2, 2], [0.1, 0.2, 0.0])
    assert model.maximum == "not proven" and 1 < model.alpha < 10


def _with_zeros_drawn(seed, shape, step, n=40):
    rng = np.random.default_rng(seed)
    dt = rng.choice([0.2, 1.0, 2.0], n)
    dy = np.floor(rng.gamma(shape * dt, 1 / shape) / step) * step
    return dt, np.round(dy, 6)


@pytest.mark.parametrize(
    "shape, step", [(0.3, 0.1), (2.0, 0.5), (20.0, 1.0), (100.0, 0.3)]
)
def test_a_fit_with_zero_increments_is_proven(shape, step):
    for seed in range(3):
        dt, dy = _with_zeros_drawn(seed, shape, step)
        model = _gamma_case(dt, dy)
        assert np.any(dy == 0) and model.maximum == "not proven"
        assert model._maximum_exists() == (True, "")
        found = model.maximum_check()
        assert found.status == "proven", (seed, found)
        assert 0 <= found.gap <= 1e-6
        none, delta = np.zeros((len(dt), 0)), dy[dy > 0].min()
        fit = np.log([model.alpha, model.beta])
        here = _with_zeros(fit, dt, dy, dy == 0, delta, none)
        assert here == pytest.approx(-model.neg_ll(), abs=1e-8)
        for away in ([0, 0], [2, 2], [-2, 0], [1, 3]):
            other = minimize(
                lambda v: -_with_zeros(v, dt, dy, dy == 0, delta, none),
                fit + away,
                method="Nelder-Mead",
            )
            assert -other.fun <= here + 1e-6


def test_no_point_of_a_triangle_is_below_its_floor():
    rng = np.random.default_rng(6)
    for seed, (shape, step) in enumerate([(0.3, 0.1), (2, 0.5), (50, 0.5)]):
        dt, dy = _with_zeros_drawn(seed, shape, step)
        delta, none = dy[dy > 0].min(), np.zeros((len(dt), 0))
        at = (float(shape), float(shape) * 1.1)
        problem = _zero_proof._Problem(
            dt, dy, delta, at, process_models._log_below
        )
        centre = np.exp(rng.normal(0, 1, (400, 1, 1)))
        size = 10.0 ** rng.uniform(-3, 0, (400, 1, 1))
        cells = centre * np.exp(size * rng.normal(size=(400, 3, 2)))
        # (it works in units in which the rate given to it is 1)
        floors = problem.floors(cells) - np.sum(dy > 0) * np.log(at[1])
        assert np.isfinite(floors).all()
        for _ in range(5):
            mix = rng.dirichlet(np.full(3, 0.5), 400)
            points = np.einsum("mi,mij->mj", mix, cells)
            for floor, v in zip(floors, points):
                there = _with_zeros(
                    np.log(v * at), dt, dy, dy == 0, delta, none
                )
                assert -there >= floor - 1e-7 * (1 + abs(there))


def test_a_point_that_is_not_the_maximum_is_not_proven():
    dt, dy = _with_zeros_drawn(1, 2.0, 0.5)
    model = _gamma_case(dt, dy)
    delta = dy[dy > 0].min()
    for share, holds in ((1.0, True), (1.01, False)):
        at = (model.alpha * share, model.beta * share)
        gap = _zero_proof.prove_zeros(
            dt, dy, delta, at, process_models._log_below
        )
        assert (gap is not None) == holds


@pytest.mark.parametrize("kind", ["gamma", "wiener"])
@pytest.mark.parametrize("q", [1, 2])
def test_the_exact_derivatives(kind, q):
    for seed, noise in enumerate((1.5, 0.5, 0.1)):
        likelihood = _LIKELIHOODS[kind](*_drawn(kind, q, seed, noise=noise))
        g = np.random.default_rng(seed).normal(scale=0.5, size=q)
        h = 1e-5
        slope, bend = [], []
        for e in np.eye(q):
            up, down = g + h * e, g - h * e
            rise = likelihood.value(up)[0] - likelihood.value(down)[0]
            slope.append(rise / (2 * h))
            turn = likelihood.slope(up) - likelihood.slope(down)
            bend.append(turn / (2 * h))
        size = 1 + np.max(np.abs(bend))
        np.testing.assert_allclose(
            likelihood.slope(g), slope, atol=1e-6 * size
        )
        np.testing.assert_allclose(
            likelihood.curvature(g), bend, atol=1e-6 * size
        )


def test_precise_readings_have_their_standard_errors():
    # a noise of a thousandth and less: a shape in the millions, whose
    # relative standard error is the root of 2 / n however large it is
    rng = np.random.default_rng(1)
    for noise in (1e-1, 1e-3, 1e-6):
        dt = rng.choice([1.0, 2.0], 60)
        Z = np.repeat([0.0, 1.0, 2.0], 20)
        for stress in (None, Z[:, None]):
            clock = dt if stress is None else dt * np.exp(0.3 * Z)
            dy = clock * (1 + noise * rng.normal(size=60) / np.sqrt(clock))
            with warnings.catch_warnings():
                warnings.simplefilter("error")
                model = GammaProcess.fit(
                    **_paths(dt, dy, stress), threshold=1e3
                )
            # (at the mean stress, 1, whose clock is exp(0.3) times as fast)
            right = noise**-2 * (1.0 if stress is None else np.exp(0.3))
            assert model.alpha == pytest.approx(right, rel=0.6)
            share = model.standard_errors()[:2] / [model.alpha, model.beta]
            np.testing.assert_allclose(share, np.sqrt(2 / 60), rtol=0.02)


def test_the_exact_covariance_is_that_of_the_likelihood():
    dt, dy, s = _drawn("gamma", 2, 4)
    Z = s * [3.0, 0.2] + [10.0, 5.0]
    model = GammaProcess.fit(**_paths(dt, dy, Z), threshold=1e3)
    scale = Z.std(axis=0)
    s = (Z - Z.mean(axis=0)) / scale
    at = np.r_[np.log([model.alpha, model.beta]), model.gamma * scale]
    neg_ll = process_models._gamma_neg_ll(
        dt, dy, np.zeros(len(dt), dtype=bool), 1.0, s
    )
    each = np.r_[model.alpha, model.beta, 1 / scale]
    right = process_models._covariance_of(neg_ll, at, each)
    np.testing.assert_allclose(model.covariance(), right, rtol=1e-3)


def test_how_far_apart_the_stresses_are_is_not_said_too_small():
    rng = np.random.default_rng(3)
    for q, size in ((1, 50), (2, 50), (2, 400), (3, 400)):
        s = rng.normal(size=(size, q))
        gaps = np.linalg.norm(s[:, None] - s[None], axis=2).max()
        assert gaps * (1 - 1e-12) <= proof._across(s) <= 2 * gaps


def test_a_stress_that_never_repeats_takes_little_memory():
    # a table of each of 20,000 stresses against each other is 3.2 GB
    import tracemalloc

    rng = np.random.default_rng(2)
    s = rng.normal(size=(20_000, 1))
    dt, dy = np.ones(20_000), rng.gamma(2.0, 0.5, 20_000)
    tracemalloc.start()
    likelihood = proof.Gamma(dt, dy, s)
    assert proof.lower_start(likelihood, np.zeros(1)) is None
    peak = tracemalloc.get_traced_memory()[1]
    tracemalloc.stop()
    assert peak < 300e6


def test_the_reason_names_the_increment_of_0_that_holds_the_fit():
    model = GammaProcess.fit([0, 1, 3], [0, 1, 1], [1, 1, 1], 20)
    assert model.maximum_exists is True
    assert "increment of 0 lasted too long" in str(model.maximum_check())


@pytest.mark.parametrize(
    "dy, z, exists",
    [
        # all that moved did so at the mean stress
        ([1.0, 2.0, 0.0, 0.0], [0, 0, 1, -1], True),
        # what moved beside it leaves a peak, or none that is known
        ([0.01, 1.0, 0.0], [0, 1, -1], True),
        ([0.01, 1.0, 2.0, 0.0], [0, 1, 2, -3], None),
        # the mean is below all that moved
        ([0.01, 1.0, 0.0], [1, 2, -1], False),
    ],
)
def test_the_mean_stress_at_the_edge_of_what_moved(dy, z, exists):
    # docs/proofs/degradation_joint.rst, Theorem 8
    dy, dt = np.array(dy), np.ones(len(dy))
    Z = np.array(z, dtype=float)[:, None]
    exact = lambda: pytest.fail("no need of it")  # noqa: E731
    assert proof.wiener_exists(dt, dy, Z, exact)[0] is exists
    if exists:
        # some clock is better than any far from it
        s = Z[:, 0] - Z.mean()

        def spread(g):
            tau = np.exp(g * s)
            return np.sum(dy**2 / tau) - dy.sum() ** 2 / tau.sum()

        near = min(spread(g) for g in np.linspace(-8, 8, 321))
        assert near < min(spread(-25.0), spread(25.0))


@pytest.mark.parametrize(
    "fitter, by", [(GammaProcess, "5"), (WienerProcess, "10")]
)
def test_a_checked_fit_names_its_theorem(fitter, by):
    x, y, i = [0, 1, 2] * 2, [0, 1, 3, 0, 4, 6], [1, 1, 1, 2, 2, 2]
    check = fitter.fit(x, y, i, 20, Z=[0, 0, 0, 1, 1, 1]).maximum_check()
    assert check.status == "proven"
    assert (
        f"degradation_joint: Theorem{'s' * (by == '5')} {by}" in check.theorem
    )


@pytest.mark.parametrize("fitter", [GammaProcess, WienerProcess])
def test_a_process_of_the_users_own_is_not_judged(fitter):
    class Mine(fitter):
        """One of the package's, of which nothing else is known."""

    x, y, i = [0, 1, 2] * 2, [0, 1, 3, 0, 4, 6], [1, 1, 1, 2, 2, 2]
    model = Mine.fit(x, y, i, 20, Z=[0, 0, 0, 1, 1, 1])
    own = "a process of the user's own"
    assert model._maximum_exists() == (None, own)
    assert model._maximum_check().why == own
    # with and without a stress, by what everyone calls
    for one in (model, Mine.fit(x, y, i, 20)):
        assert one.maximum == "not proven"
        assert one.maximum_exists is None
        assert one.maximum_check().status == "not known"


@pytest.mark.parametrize("stress", [False, True])
def test_rates_that_a_double_cannot_hold_are_not_judged(stress):
    dt, dy = np.array([1e-200, 1.0, 1.0, 1.0]), np.array([1e200, 1, 2, 3.0])
    Z = np.array([[0.0], [0.0], [1.0], [1.0]]) if stress else None
    none = np.zeros(4, dtype=bool)
    exact = lambda: pytest.fail("no need of it")  # noqa: E731
    found = [proof.gamma_exists(dt, dy, none, None, Z, exact)]
    if stress:
        found.append(proof.wiener_exists(dt, dy, Z, exact))
    else:
        found.append(proof.noise_free_exists(dt, dy, exact))
    for exists, why in found:
        assert exists is None and "too large" in why

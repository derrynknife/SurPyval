"""``qf_tvc``, the inverse of the cumulative hazard along a covariate path,
and ``Hf_tvc(..., start=)``, the cumulative hazard from an age."""

import warnings

import numpy as np
import pytest

import surpyval as sp
from surpyval import CovariatePath, StepSchedule

P = np.array([1e-6, 0.01, 0.3, 0.5, 0.9, 0.999999])
RAMP = CovariatePath.from_points(
    [0, 10, 50, 60, 100], [0.0, 1.0, 0.2, 1.5, 0.1]
)
STEPS = StepSchedule.from_changepoints([0, 6, 30], [[0.0], [1.0], [0.3]])


def _fit(name, seed=0):
    rng = np.random.default_rng(seed)
    Z = rng.uniform(0, 2, (300, 1))
    x = 100 * rng.weibull(2, 300) * np.exp(-0.5 * Z[:, 0])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return getattr(sp, name).fit(x, Z)


FAMILIES = [
    "WeibullPH",
    "WeibullAFT",
    "WeibullPO",
    "LogNormalAFT",
    "WeibullAH",
    "ExponentialPH",
    "NormalPH",
    "GumbelAFT",
]


@pytest.mark.parametrize("name", FAMILIES)
@pytest.mark.parametrize("path", [RAMP, STEPS], ids=["ramp", "steps"])
@pytest.mark.parametrize("start", [None, 0.0, 7.0, 55.0])
def test_qf_tvc_inverts_hf_tvc(name, path, start):
    m = _fit(name)
    real_line = float(m.distribution.support[0]) < 0
    if real_line and start is None:
        # Survival from -inf needs the path from -inf (refused below).
        return
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q = m.qf_tvc(P, path, start=start)
        H = m.Hf_tvc(q, path, start=start)
    target = -np.log1p(-P)
    # To the quadrature's accuracy on H (rtol 1e-10; solved to ulps).
    np.testing.assert_allclose(H, target, rtol=1e-9, atol=0)
    assert np.all(np.diff(q) > 0)
    if start is not None:
        assert np.all(q > start)
        np.testing.assert_allclose(
            m.sf_tvc(q, path, given=start), 1 - P, rtol=1e-8
        )


def test_qf_tvc_closed_form_exponential_ramp():
    # Exponential PH along Z(t) = 0.1 t: H(t) = lam (e^{0.1 b t} - 1) /
    # (0.1 b), so t(p) = log(1 + q 0.1 b / lam) / (0.1 b), q = -log(1-p);
    # from an age a, q is added to H(a).
    m = _fit("ExponentialPH")
    lam, beta = m.params
    ramp = CovariatePath.from_callable(lambda t: 0.1 * t)
    k = 0.1 * beta
    q = -np.log1p(-P)
    exact = np.log1p(q * k / lam) / k
    np.testing.assert_allclose(m.qf_tvc(P, ramp), exact, rtol=1e-9)
    a = 4.0
    H_a = lam * np.expm1(k * a) / k
    exact_a = np.log1p((q + H_a) * k / lam) / k
    np.testing.assert_allclose(m.qf_tvc(P, ramp, start=a), exact_a, rtol=1e-9)


def test_qf_tvc_constant_path_is_qf():
    for name in ["WeibullPH", "WeibullAFT", "LogNormalAFT", "WeibullPO"]:
        m = _fit(name)
        flat = CovariatePath.from_points([0], [0.7])
        np.testing.assert_allclose(
            m.qf_tvc(P, flat), m.qf(P, [[0.7]]), rtol=1e-9
        )


def test_qf_tvc_from_minus_inf_on_real_line():
    m = _fit("NormalPH")
    path = CovariatePath.from_callable(lambda t: 0.5 + 0.0 * t)
    np.testing.assert_allclose(m.qf_tvc(P, path), m.qf(P, [[0.5]]), rtol=1e-8)


def test_qf_tvc_real_line_path_from_zero_is_refused():
    m = _fit("GumbelAFT")
    with pytest.raises(ValueError, match="where this path starts"):
        m.qf_tvc([1e-6], RAMP)
    m = _fit("NormalPH")
    with pytest.raises(ValueError, match="back to -inf"):
        m.qf_tvc([0.5], RAMP)


def test_qf_tvc_ends_and_missing():
    m = _fit("WeibullPH")
    out = m.qf_tvc([0.0, 1.0, np.nan, 0.5], RAMP, start=3.0)
    assert out[0] == 3.0 and out[1] == np.inf and np.isnan(out[2])
    assert out[3] > 3.0
    assert m.qf_tvc(0.0, RAMP) == 0.0
    assert np.isnan(m.qf_tvc([0.5], RAMP, start=np.nan)).all()
    with pytest.raises(ValueError, match=r"in \[0, 1\]"):
        m.qf_tvc([1.5], RAMP)


def test_qf_tvc_keeps_query_shape():
    m = _fit("WeibullPH")
    out = m.qf_tvc(np.full((2, 3), 0.4), RAMP)
    assert out.shape == (2, 3)
    assert np.ndim(m.qf_tvc(0.4, RAMP)) == 0


def test_qf_tvc_each_value_on_its_own():
    # A value does not depend on the others asked for with it.
    m = _fit("WeibullAFT")
    many = m.qf_tvc(np.linspace(0.01, 0.99, 200), RAMP, start=5.0)
    one = m.qf_tvc(np.linspace(0.01, 0.99, 200)[[17]], RAMP, start=5.0)
    assert one[0] == pytest.approx(many[17], rel=1e-9)


def test_qf_tvc_limited_failure_is_inf():
    # A hazard that dies away: an exponential PH model whose stress is
    # driven down so fast that the integral of the hazard converges, to
    # H(inf) = lam / c for phi(t) = exp(-c t), so a fraction exp(-lam/c)
    # never fails.
    m = _fit("ExponentialPH")
    lam, beta = m.params
    c = 0.05
    path = CovariatePath.from_callable(lambda t: -c * t / beta)
    H_inf = lam / c
    p_cap = -np.expm1(-H_inf)
    p = np.array([0.5 * p_cap, 0.999 * p_cap, min(1.0, 1.001 * p_cap)])
    out = m.qf_tvc(p[p < 1], path)
    exact = -np.log1p(-(-np.log1p(-p[:2])) * c / lam) / c
    np.testing.assert_allclose(out[:2], exact, rtol=1e-8)
    if p[2] < 1:
        assert out[2] == np.inf


def test_qf_tvc_draws_lives_along_a_path():
    # Inverse transform: the draws' empirical survival matches sf_tvc.
    m = _fit("WeibullPH")
    u = np.random.default_rng(3).uniform(size=4000)
    lives = m.qf_tvc(u, RAMP, start=7.0)
    t = np.array([20.0, 50.0, 80.0])
    emp = (lives[:, None] > t[None, :]).mean(axis=0)
    np.testing.assert_allclose(emp, m.sf_tvc(t, RAMP, given=7.0), atol=0.025)


@pytest.mark.parametrize("start", [None, 700.0], ids=["from-0", "start"])
def test_issue_1509_qf_tvc_meets_1e10_on_H(start):
    # A Weibull PH along a covariate ramping with the time since the last
    # service: every answer's cumulative hazard from the start, by SciPy
    # quad at epsrel 1e-13 split at the services, is within 1e-10 of the
    # target, relatively (the issue's reproducer and seeds).
    from scipy.integrate import quad

    services = np.array([2000.0, 4500.0, 7000.0])
    edges = np.concatenate(([0.0], services))

    def z(t):
        t = np.asarray(t, dtype=float)
        last = edges[np.searchsorted(services, t, side="right")]
        return (t - last).reshape(-1, 1)

    path = CovariatePath.from_callable(z, p=1, breakpoints=services)
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.WeibullPH.fit(
            rng.weibull(2, 60) * 5000, Z=rng.random((60, 1))
        )
    model = fit.with_params([5000.0, 2.0, 1.0 / 4000.0])

    def h(a):
        return (2 / 5000) * (a / 5000) * np.exp(z([a])[0, 0] / 4000)

    def H_ref(x, s):
        cuts = [s, *services[(services > s) & (services < x)], x]
        return sum(
            quad(h, lo, hi, epsabs=0, epsrel=1e-13, limit=200)[0]
            for lo, hi in zip(cuts[:-1], cuts[1:])
        )

    p = np.random.default_rng(1).random(200)
    x = model.qf_tvc(p, path, start=start)
    target = -np.log1p(-p)
    s = 0.0 if start is None else start
    H = np.array([H_ref(xi, s) for xi in x])
    assert np.max(np.abs(H - target) / target) <= 1e-10


def test_issue_1509_qf_tvc_lower_tail():
    # Far into the lower tail, from 0 (the first panel's bracket is
    # [0, b]): the answer's H, in closed form along a constant path, is
    # within 1e-10 of the target, relatively.
    rng = np.random.default_rng(0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sp.WeibullPH.fit(
            rng.weibull(2, 60) * 5000, Z=rng.random((60, 1))
        )
    model = fit.with_params([5000.0, 0.5, 0.25])
    flat = CovariatePath.from_callable(lambda t: np.ones((np.size(t), 1)))
    p = 10.0 ** -np.arange(4.0, 41.0)
    x = model.qf_tvc(p, flat)
    H = np.sqrt(x / 5000.0) * np.exp(0.25)
    target = -np.log1p(-p)
    assert np.max(np.abs(H - target) / target) <= 1e-10


@pytest.mark.parametrize("name", ["WeibullPH", "WeibullAFT", "WeibullAH"])
def test_hf_tvc_start_is_minus_log_conditional_survival(name):
    m = _fit(name)
    x = np.array([2.0, 7.0, 9.0, 40.0, 120.0])
    for path in (RAMP, STEPS):
        H = m.Hf_tvc(x, path, start=7.0)
        np.testing.assert_allclose(
            H, -np.log(m.sf_tvc(x, path, given=7.0)), rtol=1e-12, atol=0
        )
        assert H[0] == 0.0 and H[1] == 0.0
        full = m.Hf_tvc(x, path)
        np.testing.assert_allclose(
            H[2:], full[2:] - m.Hf_tvc(7.0, path), rtol=1e-8
        )


def test_hf_tvc_start_needs_path_only_from_start_for_ph():
    m = _fit("WeibullPH")
    late = CovariatePath.from_points([5, 10], [0.0, 1.0])
    H = m.Hf_tvc([20.0], late, start=6.0)
    assert np.isfinite(H).all() and H[0] > 0
    assert m.qf_tvc(0.5, late, start=6.0) > 6.0


PERIODIC = CovariatePath.from_points([0, 5, 10], [0.0, 1.0, 0.0], period=10)


def _H_by_quad(m, path, t):
    """The cumulative hazard along ``path`` to ``t`` by scipy's quad,
    split at the path's breakpoints: the model's hazard at the path's
    value at each time."""
    from scipy.integrate import quad

    def h(s):
        return float(m.hf(np.array([s]), path(np.array([s]))[0])[0])

    edges = np.concatenate([[0.0], path.breakpoints(t), [t]])
    return sum(
        quad(h, a, b, epsabs=0, epsrel=1e-12, limit=200)[0]
        for a, b in zip(edges[:-1], edges[1:])
    )


@pytest.mark.parametrize("name", ["WeibullAH", "ExponentialAH", "WeibullPH"])
def test_issue_1627_qf_tvc_along_a_periodic_path(name):
    # Additive hazards along a periodic path raised numpy's "Maximum
    # allowed size exceeded": the quantile's bracket integrated the path
    # to 2^200 time scales, every period's breakpoints included.
    m = _fit(name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q = m.qf_tvc(P, PERIODIC)
    target = -np.log1p(-P)
    H = np.array([_H_by_quad(m, PERIODIC, t) for t in q])
    np.testing.assert_allclose(H, target, rtol=1e-8, atol=0)
    np.testing.assert_allclose(m.sf_tvc(q, PERIODIC), 1 - P, rtol=1e-8)


def test_issue_1627_a_far_time_on_a_periodic_path_is_refused_by_name():
    # Its breakpoints are counted before they are built: the refusal says
    # how many panels it would take and what to do, in place of numpy's
    # "Maximum allowed size exceeded".
    m = _fit("WeibullAH")
    with pytest.raises(ValueError, match="quadrature panels.*repeats every"):
        m.sf_tvc([1e20], PERIODIC)


@pytest.mark.parametrize("name", ["NormalPH", "GumbelAFT", "LogisticPO"])
def test_issue_1627_real_line_qf_tvc_along_a_periodic_path(name):
    # A real-line baseline asked from -inf: the bracket also grows down
    # from 0, no further than below the smallest target.
    m = _fit(name)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q = m.qf_tvc(P, PERIODIC)
        sf = m.sf_tvc(q, PERIODIC)
    np.testing.assert_allclose(sf, 1 - P, rtol=1e-8)
    assert np.all(np.diff(q) > 0)


def test_issue_1627_real_line_additive_qf_tvc_along_a_periodic_path():
    # NormalAH from -inf, the smallest probabilities included (#1661).
    m = _fit("NormalAH")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q = m.qf_tvc(P, PERIODIC)
        sf = m.sf_tvc(q, PERIODIC)
    np.testing.assert_allclose(sf, 1 - P, rtol=1e-8)
    assert np.all(np.diff(q) > 0)


SINE = CovariatePath.from_callable(lambda t: 0.5 + 0.5 * np.sin(t))


def _normal_ah_H(m, path):
    """NormalAH's cumulative hazard from -inf before 0, in closed form:
    H(t) = -log Phi(-(t - mu) / sigma) + beta int_0^t z(s) ds, the
    covariate's effect measured from 0. Before 0 the periodic path is
    -s / 5 on [-5, 0] (int_0^t z = -t^2 / 10); the sine path
    0.5 + 0.5 sin(s) (int_0^t z = (t + 1 - cos t) / 2)."""
    from scipy.special import log_ndtr

    mu, sigma, beta = m.params

    def H(t):
        t = np.asarray(t, dtype=float)
        if path is PERIODIC:
            assert np.all((t >= -5) & (t <= 0))
            area = -(t**2) / 10
        else:
            area = 0.5 * (t + 1 - np.cos(t))
        return -log_ndtr(-(t - mu) / sigma) + beta * area

    return H


@pytest.mark.parametrize("path", [PERIODIC, SINE], ids=["periodic", "sine"])
def test_issue_1661_normal_ah_small_quantiles_from_minus_inf(path):
    # Just above where H starts to rise from 0 (H is below 0, so nan,
    # before), the bracket's left end was nan and so was the answer, with
    # a negative-hazard warning though the hazard is positive throughout.
    # The ages against the closed-form H solved by Brent's method.
    from scipy.optimize import brentq

    m = _fit("NormalAH")
    H = _normal_ah_H(m, path)
    p = np.array([1e-6, 1e-3])
    target = -np.log1p(-p)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q = m.qf_tvc(p, path)
        sf = m.sf_tvc(q, path)
    exact = np.array(
        [
            brentq(lambda t: H(t) - tg, -5.0, -1.0, xtol=1e-15, rtol=1e-15)
            for tg in target
        ]
    )
    if path is PERIODIC:
        np.testing.assert_allclose(exact, [-2.287376, -2.091619], atol=1e-6)
    np.testing.assert_allclose(q, exact, rtol=1e-9, atol=0)
    np.testing.assert_allclose(H(q), target, rtol=1e-10, atol=0)
    np.testing.assert_allclose(sf, 1 - p, rtol=1e-12)


def test_issue_1661_hf_tvc_before_0_along_a_path_from_minus_inf():
    # Before 0 an additive model's H along a path is the path's own
    # integral; the value held at 0 (0.5 on the sine path) is not, and
    # its H < 0 made H nan, with a warning, where H is above 0.
    m = _fit("NormalAH")
    t = np.array([-2.5, -2.2, -1.5, -1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        H = m.Hf_tvc(t, SINE)
    np.testing.assert_allclose(H, _normal_ah_H(m, SINE)(t), rtol=1e-8)


def test_issue_1661_a_hazard_that_fell_before_0_still_warns():
    # The hazard is negative on [-5, -4], so H is nan before -4 and jumps
    # to about 0.005 there: a smaller target is never reached (nan, with
    # the warning); a larger one is solved as usual.
    from scipy.special import log_ndtr

    m = _fit("NormalAH")
    mu, sigma, _ = m.params

    def z(t):
        t = np.asarray(t, dtype=float)
        return np.where((t >= -5) & (t <= -4), -30.0, 0.0).reshape(-1, 1)

    path = CovariatePath.from_callable(z, p=1, breakpoints=[-5.0, -4.0])
    with pytest.warns(RuntimeWarning, match="additive hazard"):
        q = m.qf_tvc([1e-6, 0.01], path)
    assert np.isnan(q[0])
    H = -log_ndtr(-(q[1] - mu) / sigma)
    np.testing.assert_allclose(H, -np.log1p(-0.01), rtol=1e-9)


def test_issue_1627_a_negative_additive_hazard_on_a_periodic_path():
    # The hazard goes negative within the first period: H is nan from
    # there on, so no quantile is reached (inf), with the warning, and the
    # search stops there rather than walking on to the panel limit.
    m = _fit("WeibullAH")
    neg = CovariatePath.from_points([0, 5, 10], [1.0, -30.0, 1.0], period=10)
    with pytest.warns(RuntimeWarning, match="additive hazard"):
        q = m.qf_tvc([0.01, 0.5], neg)
    assert np.all(q == np.inf)


def test_issue_1627_a_negative_additive_hazard_on_a_step_schedule():
    # On a step schedule an additive hazard below 0 is flagged within its
    # segment only: H is nan early in it and finite later, so the search
    # goes on past a nan (it stops at one only along a CovariatePath).
    m = _fit("WeibullAH")
    low = StepSchedule.from_changepoints([0], [[-1.0]])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = m.qf_tvc([0.5, 0.9], low)
        sf = m.sf_tvc(q, low)
    assert np.all(np.isfinite(q))
    np.testing.assert_allclose(sf, [0.5, 0.1], rtol=1e-8)


def test_issue_1627_qf_tvc_on_a_short_period_near_the_origin():
    # The answers are within a few thousand periods of 0: each doubling of
    # the bracket integrates only as far as it reaches.
    m = _fit("WeibullAH")
    path = CovariatePath.from_points([0, 5e-5, 1e-4], [0, 2, 0], period=1e-4)
    p = np.array([1e-4, 1e-3])
    q = m.qf_tvc(p, path)
    H = np.array([_H_by_quad(m, path, t) for t in q])
    np.testing.assert_allclose(H, -np.log1p(-p), rtol=1e-8, atol=0)


def test_qf_tvc_before_the_baseline_starts_finds_a_rise_before_a_fall():
    # An additive hazard from an age before the baseline starts (0): H is
    # flat up to 0, rises, and the path's fall from 1 to -30 over (0, 5]
    # takes the hazard below 0 within a fraction of an age. The search
    # from the start alone stepped from -14 to 2, over the whole rise, so
    # both answers came back inf. Here they are checked against the
    # closed form, piece by piece of the path: Weibull H_0(x) = (x/a)^b
    # plus c times the integral of Z from 0 (the covariate's effect is
    # measured from 0, so the stretch before 0 adds nothing).
    from scipy.optimize import brentq

    m = _fit("WeibullAH")
    a, b, c = m.params
    path = CovariatePath.from_points([-50, 0, 5, 40], [1, 1, -30, -30])

    def H_closed(x):
        if x <= 0:
            return 0.0
        if x <= 5:
            return (x / a) ** b + c * (x - 3.1 * x**2)
        return (x / a) ** b + c * (5 - 3.1 * 25 - 30 * (x - 5))

    # The hazard is positive up to where the fall overtakes the baseline,
    # well inside (0, 5]; H rises to its peak there.
    peak = brentq(
        lambda x: b / a * (x / a) ** (b - 1) + c * (1 - 6.2 * x),
        1e-6,
        5.0,
        xtol=1e-15,
    )
    p = np.array([1e-6, 1e-4])
    target = -np.log1p(-p)
    assert np.all(target < H_closed(peak))
    exact = np.array(
        [
            brentq(lambda x: H_closed(x) - t, 0.0, peak, xtol=1e-18)
            for t in target
        ]
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        q = m.qf_tvc(p, path, start=-30.0)
    np.testing.assert_allclose(q, exact, rtol=1e-9)
    np.testing.assert_allclose(
        [H_closed(x) for x in q], target, rtol=1e-9, atol=0
    )
    np.testing.assert_allclose(q, [1.2273e-4, 0.012775], rtol=1e-3)


@pytest.mark.parametrize("start", [None, -30.0], ids=["from-0", "start"])
def test_issue_1858_a_hazard_that_falls_to_0_inside_a_segment(start):
    # Weibull H_0(x) = (x / a)^b plus c times the integral of Z from 0, x -
    # 61 x^2 / 400: the hazard is 0 at 3.4819, between two ages of the
    # search's grid, which stepped over the whole rise of H before it: both
    # answers were inf, with a warning of a negative hazard.
    from scipy.optimize import brentq

    m = _fit("WeibullAH")
    a, b, c = m.params
    path = CovariatePath.from_points([-50, 0, 200], [1, 1, -60])

    def H_closed(x):
        return (x / a) ** b + c * (x - 61 * x**2 / 400)

    peak = brentq(
        lambda x: b / a * (x / a) ** (b - 1) + c * (1 - 61 * x / 200),
        1.0,
        10.0,
        xtol=1e-14,
    )
    assert peak == pytest.approx(3.4819, abs=1e-4)
    p = np.array([0.0139, 0.01398])
    exact = [
        brentq(lambda x: H_closed(x) - t, 0.0, peak, xtol=1e-14)
        for t in -np.log1p(-p)
    ]
    np.testing.assert_allclose(exact, [3.20503155, 3.40307222], atol=1e-8)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        q = m.qf_tvc(p, path, start=start)
    np.testing.assert_allclose(q, exact, rtol=1e-8)
    # up to the peak itself, and never past it
    top = H_closed(peak)
    share = -np.expm1(-top * np.array([1 - 1e-6, 1 + 1e-6]))
    with pytest.warns(RuntimeWarning, match="additive hazard"):
        q = m.qf_tvc(share, path, start=start)
    assert q[0] == pytest.approx(peak, rel=2e-3) and q[1] == np.inf


def test_issue_1858_a_falling_baseline_on_a_step_schedule():
    # H = sqrt(t / 100) - 0.003 t rises to 0.8333 at t = 277.8, then falls:
    # the grid's ages on either side have H = 0.8315 and 0.7552.
    m = _fit("WeibullAH").with_params([100.0, 0.5, 0.001])
    peak = 100 * (0.5 / 0.3) ** 2
    top = np.sqrt(peak / 100) - 0.003 * peak
    share = np.array([0.5, 0.99, 0.9999])
    # with u = sqrt(t / 100): 0.3 u^2 - u + H = 0, its smaller root
    u = (1 - np.sqrt(1 - 1.2 * top * share)) / 0.6
    low = StepSchedule.constant([-3.0])
    q = m.qf_tvc(-np.expm1(-top * share), low)
    np.testing.assert_allclose(q, 100 * u**2, rtol=1e-9)

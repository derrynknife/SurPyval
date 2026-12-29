"""The mass of a quadrant far in the margins' tails from each family's own
form of it in logs (``copula/_small_windows``: ``_log_corner``,
``_by_corners``), against exact arithmetic and against the integral."""

import itertools

import numpy as np
import pytest
from scipy.special import log_ndtr, ndtri_exp

import surpyval as surv
from surpyval.multivariate import (
    AMH,
    Clayton,
    Frank,
    Gaussian,
    Gumbel,
    Joe,
)
from surpyval.multivariate.parametric.copula import _scores
from surpyval.multivariate.parametric.copula import _small_windows as small
from surpyval.multivariate.parametric.copula._scores import _score
from surpyval.multivariate.parametric.copula.copula import RotatedCopula

mp = pytest.importorskip("mpmath")


def _clayton(t, u, v):
    return (u**-t + v**-t - 1) ** (-1 / t)


def _gumbel(t, u, v):
    return mp.exp(-(((-mp.log(u)) ** t + (-mp.log(v)) ** t) ** (1 / t)))


def _joe(t, u, v):
    a, b = (1 - u) ** t, (1 - v) ** t
    return 1 - (a + b - a * b) ** (1 / t)


def _frank(t, u, v):
    both = mp.expm1(-t * u) * mp.expm1(-t * v)
    return -mp.log1p(both / mp.expm1(-t)) / t


def _amh(t, u, v):
    return u * v / (1 - t * (1 - u) * (1 - v))


FAMILIES = {
    "Clayton": (Clayton, _clayton, (1e-6, 0.3, 2.0, 40.0)),
    "Gumbel": (Gumbel, _gumbel, (1.0, 1.001, 1.5, 8.0, 60.0)),
    "Joe": (Joe, _joe, (1.0, 1.001, 1.5, 8.0, 60.0)),
    "Frank": (Frank, _frank, (-60.0, -3.0, 0.01, 5.0, 45.0, 300.0)),
    "AMH": (AMH, _amh, (-1.0, -0.3, 0.5, 0.99, 1.0)),
}
CHANCES = [-0.01, -0.7, -3.0, -9.0, -15.0, -30.0, -100.0, -250.0]


@pytest.mark.parametrize("name", FAMILIES)
def test_a_corner_in_400_digits(name):
    family, copula, thetas = FAMILIES[name]
    pairs = np.array(list(itertools.product(CHANCES, CHANCES)))
    lost = checked = 0
    for t, a, b in itertools.product(thetas, (-1, 1), (-1, 1)):
        ends = [-side * ndtri_exp(p) for side, p in zip((a, b), pairs.T)]
        none = np.full(len(pairs), np.nan)
        with np.errstate(all="ignore"):
            found = small._log_corner(
                family, a, b, *ends, np.array([t]), none, none
            )
        if found is None:
            continue
        with mp.workdps(400):
            for i, value in enumerate(found):
                if np.isnan(value):
                    lost += 1
                    continue
                p, q = (
                    mp.erfc(side * mp.mpf(float(end[i])) / mp.sqrt(2)) / 2
                    for side, end in zip((a, b), ends)
                )
                u, v = p if a < 0 else 1 - p, q if b < 0 else 1 - q
                mass = copula(mp.mpf(t), u, v)
                if (a, b) == (-1, 1):
                    mass = u - mass
                elif (a, b) == (1, -1):
                    mass = v - mass
                elif (a, b) == (1, 1):
                    mass = 1 - u - v + mass
                checked += 1
                assert abs(float(value - mp.log(mass))) < 5e-11
    assert checked > 400 and lost <= 20


LAWS = {
    **{name: (entry[0], entry[2][2]) for name, entry in FAMILIES.items()},
    "Clayton 90": (RotatedCopula(Clayton, 90), 2.0),
    "Gumbel 180": (RotatedCopula(Gumbel, 180), 1.5),
    "Joe 270": (RotatedCopula(Joe, 270), 1.5),
    "Gaussian": (Gaussian, 0.6),
}


@pytest.mark.parametrize("name", LAWS)
def test_windows_of_every_kind_are_the_integral(name):
    """Open below, above, or closed, in either series, near and far."""
    family, theta = LAWS[name]
    ends = [-np.inf, -6.5, -2.0, 0.4, 3.0, 7.0, np.inf]
    windows = [
        (low, high)
        for low, high in itertools.combinations(ends, 2)
        if np.isfinite(low) or np.isfinite(high)
    ]
    rows = np.array(list(itertools.product(windows, windows)))
    first, second = (
        (low, high, small._log_diff_ndtr(low, high))
        for low, high in (rows[:, d].T for d in (0, 1))
    )
    with np.errstate(all="ignore"):
        ours = small._by_corners(family, np.array([theta]), first, second)
        theirs = small._integrated(family, np.array([theta]), first, second)
    given = np.isfinite(ours)
    assert np.mean(given) > 0.7
    np.testing.assert_allclose(ours[given], theirs[given], atol=3e-8, rtol=0)


def test_a_score_reads_back_the_chance_it_is_of():
    from scipy.special import log_ndtr

    logs = -np.array([2.0, 500.0, 3e3, 3.4e5, 1e7, 1e10])
    for sign in (1, -1):
        both = (logs, np.zeros(6)) if sign < 0 else (np.zeros(6), logs)
        both = [np.where(np.abs(e) > 0, e, -1e-300) for e in both]
        back = log_ndtr(-np.abs(_score(*both)))
        np.testing.assert_allclose(back[1:], logs[1:], rtol=2e-15)


def _counted(monkeypatch):
    calls = {"integrals": 0, "margins": 0}
    integral = small._integrated
    prepared = type(Clayton)._prepare_dim

    def counted(*args):
        calls["integrals"] += 1
        return integral(*args)

    def margin(*args):
        calls["margins"] += 1
        return prepared(*args)

    monkeypatch.setattr(small, "_integrated", counted)
    monkeypatch.setattr(type(Clayton), "_prepare_dim", margin)
    return calls


def test_a_bound_of_a_joint_fit_takes_no_integral(monkeypatch):
    """Six pairs with entry: the searches go far out, where every row was an
    integral, 9,000 of them for this bound."""
    x = np.array([[3, 4], [5, 9], [8, 6], [12, 7], [6, 5], [9, 14.0]])
    t = np.array([[[2.0, np.inf]] * 2] * 6)
    model = Clayton.fit(x, margins=[surv.Weibull] * 2, how="MLE", t=t)
    calls = _counted(monkeypatch)
    region = model._lr_region()
    start = np.array(region.params, dtype=float)
    rng = np.random.default_rng(1)
    for _ in range(200):
        at = start * np.exp(rng.normal(size=5) * 1.5)
        assert region.neg_ll(at) > 0
    assert calls["integrals"] <= 2


def test_a_margin_is_worked_out_only_where_it_moved(monkeypatch):
    x = np.array([[3, 4], [5, 9], [8, 6], [12, 7], [6, 5], [9, 14.0]])
    model = Clayton.fit(x, margins=[surv.Weibull] * 2, how="MLE")
    region = model._lr_region()
    at = np.array(region.params, dtype=float) * 1.02
    calls = _counted(monkeypatch)
    first = region.neg_ll(at)
    assert calls["margins"] == 2
    for theta in (0.5, 1.0, 2.0):
        region.neg_ll(np.concatenate([[theta], at[1:]]))
    assert calls["margins"] == 2
    moved = at.copy()
    moved[2] *= 1.01
    region.neg_ll(moved)
    assert calls["margins"] == 3
    assert region.neg_ll(at) == first and calls["margins"] == 3


def test_a_step_past_the_floats_starts_no_other_search(monkeypatch):
    """Along the level ridge beside a Clayton's end a line search steps to a
    scale of e^-900: 4,000 steps without gradients followed each time, 1,283
    s for this interval's kind, where the likelihood has not said 0."""
    from surpyval._likelihood_ratio import engine

    x = np.array([[7.0, 5.6], [7.4, 4.7], [17.7, 18.2], [15.3, 15.6]])
    x = np.concatenate([x, [[4.8, 1.2]]])
    t = np.array([[[4.4, np.inf], [1.1, np.inf]]] * 5)
    model = Clayton.fit(x, margins=[surv.Weibull] * 2, how="MLE", t=t)
    region, search, used = model._lr_region(), engine.minimize, []

    def seen(*args, method=None, **kwargs):
        used.append(method)
        return search(*args, method=method, **kwargs)

    monkeypatch.setattr(engine, "minimize", seen)
    far = np.array(region.params, dtype=float)
    for theta in (1e4, 1e5, 1e6):
        assert np.isfinite(region._profile_neg_ll(0, theta))
    assert "L-BFGS-B" in used and "Nelder-Mead" not in used
    # An infinity at ordinary parameters is a support's end, and still does
    likelihood = region.neg_ll
    region.neg_ll = lambda v: np.inf if v[1] > far[1] else likelihood(v)
    region.__dict__.pop("_lr_nll_memo")
    region._profile_neg_ll(0, 2.0 * far[0])
    assert "Nelder-Mead" in used
    # and so is one where a parameter that can be 0 is 0, as a coefficient
    region._bounds[1] = (None, None)
    region.__dict__.pop("_lowest")
    region._lr_neg_ll(np.where(np.arange(far.size) == 1, 0.0, far))
    assert not region._past_floats
    region._lr_neg_ll(np.where(np.arange(far.size) == 2, 0.0, far))
    assert region._past_floats


def _far_t_tail(nu, log_t):
    """``log T_nu(-t)`` as the density times its series in ``1 / t^2``, or
    by the hypergeometric function where that is quick."""
    a, r = mp.mpf(nu) / 2, nu / mp.exp(2 * mp.mpf(log_t))
    term = total = mp.mpf(1)
    k = 0
    while abs(term) > mp.mpf(10) ** -45:
        term = -term * (k + mp.mpf(1) / 2) * r / (a + 1 + k)
        total, k = total + term, k + 1
    if nu < 1000:
        total = mp.hyp2f1(1, mp.mpf(1) / 2, a + 1, -r)
    head = mp.log(total / 2 / a) - mp.log(mp.pi) / 2
    head += mp.loggamma(a + mp.mpf(1) / 2) - mp.loggamma(a)
    return head - a * mp.log1p(1 / r) + mp.log1p(r) / 2


@pytest.mark.parametrize("nu", (100.0, 1e3, 1e5, 1e8, 1e10, 1e12, 1e14, 1e16))
def test_a_far_t_tail_in_50_digits(nu):
    """Below ``exp(-700)``, for as many degrees of freedom as a fit runs off
    to: 5,000 terms and 4e-8 off at 1e15 by the continued fraction."""
    log_t = np.array([3.7, 4.0, 5.0, 8.0, 15.0, 30.0])
    with mp.workdps(50):
        exact = np.array([float(_far_t_tail(nu, s)) for s in log_t])
    far = exact < -700
    assert far.any()
    got = _scores._log_t_tail(nu, log_t)[far]
    np.testing.assert_allclose(got, exact[far], rtol=1e-14)
    # and back to the score it is of
    z = -np.array([37.5, 45.0, 100.0, 1e3])
    sign, log_score = _scores._t_scores(z, nu)
    back = _scores._log_t_tail(nu, log_score)
    np.testing.assert_array_equal(sign, -1.0)
    np.testing.assert_allclose(back, log_ndtr(z), rtol=1e-13)


@pytest.mark.parametrize("family", (Clayton, Gumbel, Frank, Joe, Gaussian))
@pytest.mark.parametrize("window", (None, np.inf, 20.0))
def test_failures_whose_chance_underflows_are_no_peak(family, window):
    """Values of 5 to 12 of a Weibull of scale 1000 and shape 1e4 have a
    chance of e^(-4e4) to have failed: a likelihood of e^(5e11) for each
    such row, from its score taken as minus infinity."""
    x = np.array([[5.0, 6.0], [7.0, 9.0], [8.0, 7.0], [9.0, 12.0]])
    t = None
    if window is not None:
        t = np.array([[[3.0, window], [4.0, window]]] * len(x))
    model = family.fit(x, margins=[surv.Weibull] * 2, how="MLE", t=t)
    region = model._lr_region()
    at_fit = region.neg_ll(region.params)
    theta = 0.5 if family is Gaussian else 2.0
    for shape in (1e4, 1e8, 1e17):
        far = np.array([theta, 1e3, shape, 1e3, shape])
        assert region.neg_ll(far) > at_fit

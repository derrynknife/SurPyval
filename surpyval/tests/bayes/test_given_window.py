"""Bayesian fits with units whose window has next to no chance: one that
entered long after the others failed, or is seen only if it failed long
before them. The likelihoods against their formula with 400 digits, and fits
against a grid written by hand."""

import warnings

import numpy as np
import pytest
from autograd import value_and_grad
from scipy import stats

import surpyval as sp
from surpyval.bayes import LogLikelihood, _given_window
from surpyval.bayes._lean import LeanLikelihood
from surpyval.bayes._lean_fast import FastLikelihood

INF = np.inf
#: xl, xr, c, n, tl, tr: units found failed long after an entry ...
SURE = [(34.9, 34.9, -1, 3, 28.7, INF), (30.0, 30.0, -1, 2, 20.1, 40.0)]
#: ... of which something else is known ...
KNOWN = [
    (28.9, 28.9, 0, 1, 28.7, INF),
    (28.8, 28.8, 1, 1, 28.7, INF),
    (28.8, 29.0, 2, 2, 28.7, INF),
    (28.8, 28.8, 1, 1, 28.7, 29.5),
]
#: ... and ordinary ones, with ordinary windows
OTHERS = [
    (3.0, 3.0, 0, 3, -INF, INF),
    (5.0, 5.0, 1, 2, -INF, INF),
    (4.0, 4.0, 0, 2, 1.0, INF),
    (2.0, 4.5, 2, 1, -INF, INF),
    (3.5, 3.5, -1, 2, -INF, 9.0),
]


def mirrored(rows):
    """The rows with time run backwards."""
    return [
        (-b, -a, -c if c < 2 else c, n, -e, -s) for a, b, c, n, s, e in rows
    ]


def data_of(rows):
    xl, xr, c, n, tl, tr = (np.array(v) for v in zip(*rows))
    x = np.column_stack([xl, xr])
    return sp.SurpyvalData(x, c, n, t=np.column_stack([tl, tr]))


def exactly(name, rows, params, gamma=0.0, share=1.0, zeros=0.0):
    """The log-likelihood with 400 digits: each chance from the tail that it
    is in."""
    mpmath = pytest.importorskip("mpmath")
    mp, mpf, log, exp = mpmath.mp, mpmath.mpf, mpmath.log, mpmath.exp
    with mp.workdps(400):
        a, b = (mpf(float(v)) for v in params)
        gamma, share, zeros = mpf(gamma), mpf(share), mpf(zeros)
        start = 0 if name in ("Weibull", "Gompertz") else -INF

        def low(H):
            return log(-mpmath.expm1(-H))

        def at(x):
            """log f, log S and log F"""
            x = mpf(float(x)) - gamma
            z = (x - a) / b
            if name == "Gumbel":
                return z - log(b) - exp(z), -exp(z), low(exp(z))
            if name == "GumbelLEV":
                return -z - log(b) - exp(-z), low(exp(-z)), -exp(-z)
            if name == "Gompertz":
                H = b / a * mpmath.expm1(a * x)
                return log(b) + a * x - H, -H, low(H)
            if name == "Weibull":
                H = (x / a) ** b
                return log(b / x) + b * log(x / a) - H, -H, low(H)
            f = -z * z / 2 - log(2 * mp.pi) / 2 - log(b)
            up, down = (mpmath.erfc(s * z / mp.sqrt(2)) / 2 for s in (1, -1))
            return f, log(up), log(down)

        def chance(since, until):
            """The log chance of a failure in the window."""
            late = since > -INF and since - gamma > start
            if not late:
                since_f = mpf(0)
            else:
                since_f = exp(at(since)[2])
            held = zeros if since <= 0 and until >= 0 else mpf(0)
            if until == INF:
                if late:
                    alone = (share - zeros) * exp(at(since)[1])
                else:
                    alone = share - zeros
                return log(held + 1 - share + alone)
            if late and since_f > 0.5:
                S, T = at(since)[1], at(until)[1]
                alone = exp(S) * -mpmath.expm1(T - S)
            else:
                alone = exp(at(until)[2])
                if late:
                    F, G = at(since)[2], at(until)[2]
                    alone = alone * -mpmath.expm1(F - G)
            return log(held + (share - zeros) * alone)

        total = mpf(0)
        for xl, xr, c, n, tl, tr in rows:
            if c == 0:
                term = log(share - zeros) + at(xl)[0]
            else:
                term = chance(*{-1: (tl, xr), 1: (xl, tr), 2: (xl, xr)}[c])
            total += n * (term - chance(tl, tr))
        return float(total)


LATE = {
    "Gumbel": [(5.0, 0.6), (4.0, 0.8), (6.0, 3.0)],
    "Gompertz": [(1.6, 1e-3), (2.5, 1e-4), (0.1, 0.1)],
    "Weibull": [(4.0, 17.0), (5.0, 12.0), (6.0, 1.5)],
    "Normal": [(4.0, 0.05), (4.0, 0.01), (5.0, 2.0)],
}
EARLY = {
    "GumbelLEV": [(-5.0, 0.6), (-4.0, 0.8), (-6.0, 3.0)],
    "Normal": [(-4.0, 0.05), (-4.0, 0.01), (-5.0, 2.0)],
}
CASES = [
    (name, rows, params)
    for some in (SURE + OTHERS, SURE + KNOWN + OTHERS)
    for laws, rows in ((LATE, some), (EARLY, mirrored(some)))
    for name, points in laws.items()
    for params in points
]


@pytest.mark.parametrize("name, rows, params", CASES)
def test_each_likelihood_of_the_bayesian_fits(name, rows, params):
    """The grid's, the sampler's by autograd and the one written by hand."""
    dist, data = getattr(sp, name), data_of(rows)
    exact = exactly(name, rows, params)
    public = LogLikelihood(dist, data)
    assert public(np.array(params)) == pytest.approx(exact, rel=1e-12)
    by_row = public.pointwise(np.array(params))
    assert by_row @ data.n == pytest.approx(exact, rel=1e-12)

    slope = []
    for i, size in enumerate(np.abs(params)):
        up, down = np.array(params), np.array(params)
        up[i] += 1e-7 * size
        down[i] -= 1e-7 * size
        rise = exactly(name, rows, up) - exactly(name, rows, down)
        slope.append(rise / (up[i] - down[i]))
    forms = [value_and_grad(LeanLikelihood(dist, data))]
    fast = FastLikelihood.build(dist, data)
    assert (fast is not None) == (name in ("Weibull", "Normal"))
    for form in [*forms, *([fast] if fast is not None else [])]:
        value, gradient = form(np.array(params))
        assert value == pytest.approx(exact, rel=1e-12)
        assert gradient == pytest.approx(slope, rel=1e-5, abs=1e-5)


@pytest.mark.parametrize("name", ["Gumbel", "Gompertz", "Weibull"])
def test_with_an_offset_and_with_zeros(name):
    dist, rows = getattr(sp, name), SURE + KNOWN + OTHERS
    params, data = LATE[name][0], data_of(rows)
    for gamma in (-0.5, 0.4):
        exact = exactly(name, rows, params, gamma=gamma)
        P = np.array([gamma, *params])
        for form in (LogLikelihood, LeanLikelihood):
            ours = form(dist, data, offset=True)(P)
            assert ours == pytest.approx(exact, rel=1e-12)
    if name != "Gumbel":
        exact = exactly(name, rows, params, zeros=0.2)
        for form in (LogLikelihood, LeanLikelihood):
            ours = form(dist, data, zi=True)(np.array([*params, 0.2]))
            assert ours == pytest.approx(exact, rel=1e-12)


def test_with_a_limited_share():
    """A window that ends early holds the share as its rows do; a unit is
    alive at its entry with at least the share that never fails."""
    rows, params = mirrored(SURE + OTHERS), (-5.0, 0.6)
    # (no entry: that one tells of the units that never fail)
    rows = [row for row in rows if row[4] == -INF]
    exact = exactly("GumbelLEV", rows, params, share=0.7)
    for form in (LogLikelihood, LeanLikelihood):
        ours = form(sp.GumbelLEV, data_of(rows), lfp=True)
        assert ours(np.array([*params, 0.7])) == pytest.approx(
            exact, rel=1e-12
        )


def test_with_a_limited_share_and_a_window_far_out_at_both_ends():
    """Those that never fail are outside it, so the share cancels."""
    rows = [(24.5, 24.5, -1, 1, 24.0, 26.0), *OTHERS]
    params = (5.0, 0.4)
    exact = exactly("Gumbel", rows, params, share=0.8)
    for form in (LogLikelihood, LeanLikelihood):
        ours = form(sp.Gumbel, data_of(rows), lfp=True)
        assert ours(np.array([*params, 0.8])) == pytest.approx(
            exact, rel=1e-12
        )


def test_ordinary_data_are_added_up_as_they_were(monkeypatch):
    def never(*args):
        raise AssertionError("taken given a window")

    for module in ("likelihood", "_lean"):
        monkeypatch.setattr(
            f"surpyval.bayes.{module}.terms_given_window", never
        )
    data, P = data_of(OTHERS), np.array([[5.0, 0.6], [4.0, 1.0], [6.0, 3.0]])
    public = LogLikelihood(sp.Gumbel, data)(P)
    lean = LeanLikelihood(sp.Gumbel, data)
    assert [float(lean(p)) for p in P] == pytest.approx(public, rel=1e-13)
    assert _given_window.HUGE == 1e5


X, C = np.array([4.0, 5.0, 5.5, 6.0, 7.0]), np.array([0, 0, 0, 1, 0])
PRIORS = {
    "Gumbel": (("norm", 5, 3), ("gamma", 2, 2)),
    "Weibull": (("gamma", 4, 0.7), ("gamma", 2, 0.4)),
    "Gompertz": (("gamma", 2, 2), ("gamma", 1, 50)),
}


def by_hand(name, entry):
    """The survival at 5 and its 95% interval by a grid of 1,500 x 1,500."""
    ranges = {
        "Gumbel": (np.linspace(-10, 20, 1500), np.geomspace(3e-3, 20, 1500)),
        "Weibull": (np.geomspace(0.5, 60, 1500), np.geomspace(0.01, 60, 1500)),
        "Gompertz": (
            np.geomspace(1e-4, 12, 1500),
            np.geomspace(1e-11, 3, 1500),
        ),
    }[name]
    a, b = np.meshgrid(*ranges, indexing="ij")
    log_post = np.zeros(a.shape)
    for v, (kind, p, q), line in zip((a, b), PRIORS[name], ranges):
        if kind == "norm":
            log_post += stats.norm.logpdf(v, p, q)
        else:
            log_post += stats.gamma.logpdf(v, p, scale=1 / q)
        if line[0] > 0:
            log_post += np.log(v)

    def hazards(x):
        """log h, H"""
        if name == "Gumbel":
            return (x - a) / b - np.log(b), np.exp((x - a) / b)
        if name == "Weibull":
            u = np.log(x / a)
            return np.log(b / x) + b * u, np.exp(b * u)
        return np.log(b) + a * x, b / a * np.expm1(a * x)

    with np.errstate(all="ignore"):
        for x, c in zip(X, C):
            log_h, H = hazards(x)
            log_post += (log_h if c == 0 else 0.0) - H
        # (the chance to fail since the entry, itself)
        since = hazards(entry + 0.5)[1] - hazards(entry)[1]
        since = np.where(np.isnan(since), np.inf, since)
        log_post += np.log(-np.expm1(-since))
    weight = np.exp(log_post - np.nanmax(log_post)).ravel()
    weight = np.nan_to_num(weight) / np.nansum(weight)
    alive = np.exp(-hazards(5.0)[1]).ravel()
    order = np.argsort(alive)
    ends = np.searchsorted(np.cumsum(weight[order]), [0.025, 0.975])
    return [float(weight @ alive), *alive[order][ends]]


@pytest.mark.parametrize("method", ["grid", "auto"])
@pytest.mark.parametrize("entry", [13.0, 24.0, 60.0])
@pytest.mark.parametrize("name", list(PRIORS))
def test_a_late_unit_does_not_take_the_posterior(name, entry, method):
    """A Gumbel's survival came out as 0.41, from 0 to 1, for 0.70, from 0.38
    to 0.93, and nothing warned."""
    dist = getattr(sp, name)
    given = {"norm": sp.Normal, "gamma": sp.Gamma}
    priors = {
        parameter: given[kind].from_params([p, q])
        for parameter, (kind, p, q) in zip(dist.parameter_names, PRIORS[name])
    }
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model = dist.fit_bayes(
            [*X, entry + 0.5],
            [*C, -1],
            tl=[*[-INF] * 5, entry],
            priors=priors,
            method=method,
        )
    ours = [float(model.sf([5.0])[0]), *np.ravel(model.cri([5.0], on="sf"))]
    assert ours == pytest.approx(by_hand(name, entry), abs=3e-3)

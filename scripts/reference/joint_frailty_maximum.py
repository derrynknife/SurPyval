"""An independent check that the joint frailty model's conformance fit is
the maximum of its likelihood, and a high-precision value of the
likelihood where the likelihood-ratio profiles once read one above it.

It prints the values typed into
``surpyval/tests/recurrent/test_joint_frailty.py``
(``INDEPENDENT_MAXIMUM`` and ``OLD_PROFILE_POINTS``):

* the maximum of the marginal likelihood of the conformance case's data
  (``joint_frailty_data`` in ``surpyval/tests/conformance``), written
  here from the rows alone (none of SurPyval's likelihood code): each
  unit's frailty integral on a fixed grid of 15001 points in
  ``w = log u`` from -60 to 15, every term in logs, maximised by
  Nelder-Mead (adaptive, restarted five times) from eight starts; the
  best point and SurPyval's fit then evaluated with scipy's adaptive
  quadrature at a relative tolerance of 1e-13;
* the negative log-likelihood, at 50 digits (mpmath), at two points the
  likelihood-ratio searches reached where the frailty integral once lost
  its terminal term (``B`` of 5.7e-310 times a capped ``e^(alpha w)``)
  and read a likelihood far above the fit's (``OLD_PROFILE_POINTS``):
  on the terminal_shape profile (terminal_shape 141.3, alpha 961.3),
  -2050.5 for 363.35, and on the terminal coefficient's (-4.096, with
  terminal_shape 1757 and alpha 2890), -125186 for 2569.4; the fit's is
  360.68.

Run from the repository root, with mpmath installed (it is not a
SurPyval dependency; the ``precision`` extra has it). The maximisation
takes about half an hour on one core::

    python scripts/reference/joint_frailty_maximum.py
"""

import sys
import warnings
from pathlib import Path

import mpmath
import numpy as np
from scipy.integrate import quad
from scipy.optimize import minimize
from scipy.special import gammaln, logsumexp

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from surpyval.recurrent import JointFrailty  # noqa: E402
from surpyval.tests.conformance.registry_fixtures import (  # noqa: E402
    joint_frailty_data,
)

DATA = joint_frailty_data()

#: The points of the old terminal_shape and terminal coefficient
#: profiles (in the order of ``parameter_names``): recurrent scale and
#: shape, terminal scale and shape, theta, alpha, the recurrent and the
#: terminal coefficient
OLD_PROFILE_POINTS = np.array(
    [
        [
            11.024740044807167,
            1.1838712453492566,
            28.093524497713016,
            141.30120633301385,
            0.06676425828382171,
            961.2947285446154,
            0.44574181400399204,
            7.178119384602282,
        ],
        [
            11.469585546435033,
            1.1901337804943763,
            29.39174854466767,
            1756.7717274533431,
            0.01680481965231221,
            2889.623213402316,
            0.6185322351699994,
            -4.0959366806657735,
        ],
    ]
)


def _units():
    x, i, c = DATA["x"], DATA["i"], DATA["c"]
    term, z = DATA["terminal"], DATA["Z"][:, 0]
    events, end, delta, Z = [], [], [], []
    for k in np.unique(i):
        rows = i == k
        events.append(x[rows & (c == 0)])
        end.append(x[rows & (c == 1)][0])
        delta.append(float(term[rows & (c == 1)][0]))
        Z.append(z[rows][0])
    return events, np.array(end), np.array(delta), np.array(Z)


EVENTS, END, DELTA, Z = _units()
N = np.array([e.size for e in EVENTS], dtype=float)
ALL_EVENTS = np.concatenate(EVENTS)
GRID = np.linspace(-60.0, 15.0, 15001)


def parts(p):
    """The constant, and each unit's ``D``, ``log A`` and ``log B``."""
    rs, rk, ts, tk, theta, alpha, b, g = p
    log_A = b * Z + rk * (np.log(END) - np.log(rs))
    log_B = g * Z + tk * (np.log(END) - np.log(ts))
    log_r0 = (
        np.log(rk) - np.log(rs) + (rk - 1) * (np.log(ALL_EVENTS) - np.log(rs))
    )
    log_l0 = np.log(tk) - np.log(ts) + (tk - 1) * (np.log(END) - np.log(ts))
    const = (
        np.sum(log_r0) + np.sum(N * b * Z) + np.sum(DELTA * (g * Z + log_l0))
    )
    return const, N + alpha * DELTA, log_A, log_B


def log_density(w, theta):
    """The gamma frailty's (mean 1, variance theta) log-density in w."""
    k = 1.0 / theta
    return k * w - k * np.exp(w) + k * np.log(k) - gammaln(k)


def nll_grid(p):
    const, D, log_A, log_B = parts(p)
    w = GRID[None, :]
    with np.errstate(over="ignore"):
        h = (
            D[:, None] * w
            - np.exp(np.minimum(log_A[:, None] + w, 700.0))
            - np.exp(np.minimum(log_B[:, None] + p[5] * w, 700.0))
            + log_density(w, p[4])
        )
    step = np.log(GRID[1] - GRID[0])
    return -(const + np.sum(logsumexp(h, axis=1) + step))


def nll_quad(p):
    const, D, log_A, log_B = parts(p)
    alpha, theta = p[5], p[4]
    total = 0.0
    for d, la, lb in zip(D, log_A, log_B):

        def h(w, d=d, la=la, lb=lb):
            return (
                d * w
                - np.exp(min(la + w, 700.0))
                - np.exp(min(lb + alpha * w, 700.0))
                + log_density(w, theta)
            )

        values = [h(w) for w in GRID]
        peak, top = GRID[int(np.argmax(values))], max(values)
        value, _ = quad(
            lambda w: np.exp(h(w) - top),
            peak - 60.0,
            peak + 15.0,
            points=[peak],
            epsabs=0,
            epsrel=1e-13,
            limit=1000,
        )
        total += np.log(value) + top
    return -(const + total)


def nll_mpmath(p):
    """At 50 digits: each unit's integral split about its peak (found by
    bisection on the slope, which falls strictly) out to where the
    integrand has fallen by e^-80."""
    const, D, log_A, log_B = parts(p)
    mp = mpmath.mp
    mp.dps = 50
    alpha, theta = mpmath.mpf(p[5]), mpmath.mpf(p[4])
    k = 1 / theta
    total = mpmath.mpf(0)
    for d, la, lb in zip(D, log_A, log_B):
        d = mpmath.mpf(d)
        A, B = mpmath.exp(mpmath.mpf(la)), mpmath.exp(mpmath.mpf(lb))

        def h(w):
            return (
                (d + k) * w
                - (A + k) * mpmath.exp(w)
                - B * mpmath.exp(alpha * w)
                + k * mpmath.log(k)
                - mpmath.loggamma(k)
            )

        def slope(w):
            return (
                d
                + k
                - (A + k) * mpmath.exp(w)
                - alpha * B * mpmath.exp(alpha * w)
            )

        lo, hi = mpmath.mpf(-40), mpmath.mpf(40)
        for _ in range(220):
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if slope(mid) > 0 else (lo, mid)
        peak = (lo + hi) / 2
        top = h(peak)

        def end(sign):
            near, far = mpmath.mpf(0), mpmath.mpf("1e-4")
            while h(peak + sign * far) > top - 80:
                near, far = far, 2 * far
            for _ in range(100):
                mid = (near + far) / 2
                inside = h(peak + sign * mid) > top - 80
                near, far = (mid, far) if inside else (near, mid)
            return far

        left, right = end(-1), end(1)
        cuts = [peak - left, peak, peak + right]
        for f in (1e-3, 1e-2, 0.1, 0.3, 0.6):
            cuts += [peak - f * left, peak + f * right]
        value = mpmath.quad(lambda w: mpmath.exp(h(w) - top), sorted(cuts))
        total += mpmath.log(value) + top
    return -(mpmath.mpf(const) + total)


POSITIVE = np.arange(8) < 5


def natural(u):
    return np.where(POSITIVE, np.exp(u), u)


def search(p):
    with np.errstate(divide="ignore"):
        return np.where(POSITIVE, np.log(np.abs(p)), p)


def objective(u):
    with np.errstate(all="ignore"):
        value = nll_grid(natural(u))
    return value if np.isfinite(value) else 1e300


def main():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = JointFrailty.fit(**DATA)
    p_fit = np.asarray(fit.params, dtype=float)
    rng = np.random.default_rng(20261216)
    truth = np.array([10.0, 1.2, 20.0, 1.5, 0.5, 1.0, 0.5, 0.3])
    starts = [search(truth), search(np.array([5, 1, 40, 1, 1, 0, 0, 0.0]))]
    starts += [search(truth) + rng.normal(0, 0.7, 8) for _ in range(6)]
    results = []
    for start in starts:
        u = start
        for _ in range(5):
            res = minimize(
                objective,
                u,
                method="Nelder-Mead",
                options={
                    "xatol": 1e-9,
                    "fatol": 1e-12,
                    "maxfev": 12000,
                    "adaptive": True,
                },
            )
            u = res.x
        results.append(res)
        print("start", np.round(natural(start), 4), "->", repr(res.fun))
    best = min(results, key=lambda r: r.fun)
    p_best = natural(best.x)
    spread = max(abs(r.fun - best.fun) for r in results)
    print("the starts' grid optima within", spread, "of each other")
    print("INDEPENDENT_MAXIMUM params", repr(p_best.tolist()))
    print("  neg_ll (quad)", repr(nll_quad(p_best)))
    print("SurPyval's fit", repr(p_fit.tolist()))
    print("  neg_ll (quad)", repr(nll_quad(p_fit)))
    print("  neg_ll (SurPyval)", repr(float(fit.neg_ll())))
    for point in OLD_PROFILE_POINTS:
        print(
            "OLD_PROFILE_POINTS neg_ll (50 digits)",
            mpmath.nstr(nll_mpmath(point), 20),
        )


if __name__ == "__main__":
    main()

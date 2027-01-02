"""Checks of docs/proofs/regressions_by_moments.rst, theorem by theorem.

PYTHONPATH=. python research/regressions_by_moments/checks.py
"""

import itertools
import warnings

import numpy as np
from scipy.optimize import minimize

import surpyval as sp
from surpyval.univariate.regression import _direct_moments as direct

warnings.simplefilter("ignore")
EPS = np.finfo(float).eps


def sample(rng, n, p, shape):
    Z = rng.normal(size=(n, p)) * np.exp(rng.uniform(-3, 3, p))
    Z += rng.normal(size=p)
    c = rng.normal(size=p) / Z.std(axis=0)
    mean = np.exp(rng.uniform(-5, 5) - (Z - Z.mean(0)) @ c)
    x = mean * rng.weibull(shape, n)
    return x, Z, rng.integers(1, 4, n).astype(float)


def look(U, x, n, theta):
    r = x * np.exp(-U @ theta)
    A = (U * (n * r)[:, None]).T @ U
    g = U.T @ (n * (1 - r))
    inv = np.linalg.inv(A)
    K = np.sqrt(np.max(np.sum((U @ inv) * U, axis=1)))
    return r, A, g, inv, K, np.sqrt(g @ inv @ g)


def coefficients(rng):
    """Theorems 1 to 3."""
    apart, over, tight, steps, worst = 0, 0, 0.0, [], 0.0
    for _ in range(400):
        n, p = int(rng.integers(5, 200)), int(rng.integers(1, 4))
        x, Z, k = sample(rng, n, p, float(np.exp(rng.uniform(-0.7, 1.5))))
        if n <= p + 2:
            continue
        found = direct.moment_coefficients(x, Z, k)
        steps.append(found.steps)
        U = np.column_stack([np.ones(n), Z])
        r = x * np.exp(-U @ found.theta)
        size = np.abs(U).T @ (k * (1 + r))
        apart = max(apart, np.max(np.abs(U.T @ (k * (r - 1))) / size))
        # Theorems 2 and 3 (b), from places around the answer
        for _ in range(10):
            v = rng.normal(size=p + 1) / np.abs(U).max(0)
            t = found.theta + v * np.exp(rng.uniform(-6, 1))
            r, A, g, inv, K, lam = look(U, x, k, t)
            s = K * lam
            if s < 1:
                off = np.max(np.abs(U @ (t - found.theta)))
                over += off > -np.log1p(-s) * (1 + 1e-6) + 1e-12
                tight = max(tight, off / -np.log1p(-s))
            if 1e-4 < s <= 0.25:
                *_, K2, lam2 = look(U, x, k, t - inv @ g)
                bound = np.exp(s) * (np.expm1(s) - s)
                worst = max(worst, K2 * lam2 / bound)
    print("equations (1) hold to within, of their terms:", apart)
    print("steps, most and median:", max(steps), np.median(steps))
    print("Theorem 2 broken:", over, "; largest share of the bound:", tight)
    print("Theorem 3 (b), largest share of the bound:", worst)


def beside_the_exponential(rng):
    worst = 0.0
    for _ in range(20):
        x, Z, k = sample(rng, 60, 2, 1.0)
        found = direct.moment_coefficients(x, Z, k)
        fit = sp.ExponentialAFT.fit(x, Z, n=k.astype(int))
        off = np.abs(fit.phi_params + found.theta[1:]) * Z.std(axis=0)
        worst = max(worst, off.max())
    print("against ExponentialAFT.fit, in units of the covariates:", worst)


def explained(rng):
    """Theorem 4: when there is no answer."""
    wrong, missed, near = 0, 0, 0
    for _ in range(2000):
        n, p = int(rng.integers(4, 60)), int(rng.integers(1, 4))
        Z = rng.normal(size=(n, p)) * np.exp(rng.uniform(-6, 6, p))
        Z += rng.normal(size=p) * np.exp(rng.uniform(-3, 5, p))
        c = rng.normal(size=p) * np.exp(rng.uniform(-3, 2)) / Z.std(axis=0)
        start = rng.uniform(-20, 20)
        logs = start + Z @ c
        if n <= p + 1 or np.max(np.abs(logs)) > 300:
            continue
        x = np.exp(logs)
        # (the ages are themselves off by the rounding of these sums)
        found = direct.moment_coefficients(x, Z, np.ones(n))
        missed += not found.explained
        moved = x * np.exp(1e-9 * rng.normal(size=n))
        found = direct.moment_coefficients(moved, Z, np.ones(n))
        wrong += found.explained
        near += direct.weibull_by_moments(found, np.ones(n)) is None
    print("explained and not seen:", missed, "; moved by 1e-9 and refused:")
    print("  ", wrong, near)


def baseline(rng):
    """The doctests' example, and Theorem 5 against the one-sample fits."""
    r = np.array([0.5, 1.5, 0.75, 1.25])
    for how in ("MOM", "MPS"):
        print("one sample,", how, sp.Weibull.fit(2 * r, how=how).params)
    worst = {"MOM": 0.0, "MPS": 0.0}
    for _ in range(60):
        x, Z, k = sample(rng, int(rng.integers(5, 80)), 2, 1.7)
        found = direct.moment_coefficients(x, Z, k)
        r = np.exp(found.log_ratio)
        one = direct.weibull_by_moments(found, k)
        two = direct.by_spacings(found, k, sp.Weibull)
        for how, fit in (("MOM", one), ("MPS", two)):
            by = sp.Weibull.fit(r, n=k.astype(int), how=how).params
            worst[how] = max(worst[how], abs(by[1] / fit.params[1] - 1))
    print("shape against the one-sample fit of the ratios:", worst)


def profile(e):
    """The highest log product of spacings of one sample on the log age."""
    e = np.sort(e)
    sd = np.std(e)
    s = np.r_[0.0, np.diff(e)]

    def minus(t):
        b = np.exp(t[1]) / sd
        z = b * (e - e.mean()) - t[0]
        P = np.exp(np.minimum(z, 600.0))
        with np.errstate(all="ignore"):
            d = P[:-1] * np.expm1(b * s[1:])
            v = np.log(-np.expm1(-P[0])) - P[-1]
            v += np.sum(-P[:-1] + np.log(-np.expm1(-d)))
        return -v if np.isfinite(v) else 1e10

    best = minimize(
        minus,
        [0.5, 0.0],
        method="Nelder-Mead",
        options={"xatol": 1e-7, "fatol": 1e-9},
    )
    return -best.fun


def one_line(rng):
    """Theorem 6: a peak in every cell."""
    for n in (5, 8, 10):
        z = rng.normal(size=n)
        t = 1.0 + 0.5 * z + np.log(rng.weibull(2.0, n))
        cross = np.sort(
            [
                (t[i] - t[j]) / (z[i] - z[j])
                for i, j in itertools.combinations(range(n), 2)
            ]
        )
        peaks, broken, tops = 0, 0, []
        for lo, hi in zip(cross[:-1], cross[1:]):
            # (close to an end of the cell and far from it)
            q = np.array([1e-9, 1e-6, 1e-3, 0.1, 0.3, 0.5, 0.7, 0.9])
            q = np.r_[q, 1 - q[:4]]
            q.sort()
            values = []
            for g in lo + q * (hi - lo):
                e = np.sort(t - g * z)
                v = profile(e)
                w = np.diff(e).min()
                broken += v > np.log(w / np.ptp(e)) - 2 + 1e-9
                values.append(v)
            inner = max(values[1:-1])
            peaks += inner > max(values[0], values[-1])
            at = lo + q[int(np.argmax(values))] * (hi - lo)
            tops.append((inner, at))
        tops.sort(reverse=True)
        print(
            f"{n} units: {len(cross) - 1} cells, {peaks} with a peak inside,",
            f"ceiling broken {broken}; the three highest (value, slope):",
            [(round(v, 2), round(float(g), 3)) for v, g in tops[:3]],
        )


def units(rng):
    """Theorems 7 and 8."""
    worst = np.zeros(3)
    for _ in range(100):
        x, Z, k = sample(rng, 40, 2, 1.5)
        B, h = rng.normal(size=(2, 2)), rng.normal(size=2)
        by = 10 ** rng.uniform(-6, 6)
        found = [
            direct.moment_coefficients(*a, k)
            for a in ((x, Z), (by * x, Z), (x, Z @ B.T + h))
        ]
        for i, second in enumerate(
            (direct.weibull_by_moments, direct.by_spacings)
        ):
            fits = []
            for f in found:
                scale, beta = second(f, k, sp.Weibull).params
                fits.append(
                    (scale * np.exp(f.theta[0]), beta, -f.theta[1:]),
                )
            a, b, c = fits
            d = np.linalg.solve(B.T, a[2])
            off = [
                abs(b[0] / a[0] / by - 1),
                abs(b[1] / a[1] - 1),
                np.max(np.abs(b[2] / a[2] - 1)),
                abs(c[0] / a[0] / np.exp(d @ h) - 1),
                abs(c[1] / a[1] - 1),
                np.max(np.abs(c[2] / d - 1)),
            ]
            worst[i] = max(worst[i], *off)
            z, at = Z[:5], x[:5]
            H1 = sp.WeibullAFT.Hf(at, z, *a[:2], *a[2])
            H2 = sp.WeibullPH.Hf(at, z, *a[:2], *(a[1] * a[2]))
            worst[2] = max(worst[2], np.max(np.abs(H1 / H2 - 1)))
    print("other units, by moments and by spacings, off by:", worst[:2])
    print("the two models' hazards apart by:", worst[2])


if __name__ == "__main__":
    for k, check in enumerate(
        (
            coefficients,
            beside_the_exponential,
            explained,
            baseline,
            one_line,
            units,
        )
    ):
        check(np.random.default_rng([2423, k]))

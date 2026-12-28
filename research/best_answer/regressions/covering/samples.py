"""Random samples for the checks of the cover, and a likelihood of its own."""

import numpy as np
from mpmath import mp, mpf

mp.dps = 400  # (chances far down a tail are differences)


def sample(rng, n, p, kind, law, rows="any", cens=0.3):
    """(X, l, s, e, r, n), ages on [0, 1]. kind: "late" (windows that open),
    "end" (that end) or "both"; rows: "run" (failures and running units) or
    "any" (found failed and ranges too)."""
    X = np.column_stack(
        [np.ones(n)] + [np.round(rng.normal(size=n), 2) for _ in range(p)]
    )
    noise = {
        "logit": lambda: rng.logistic(size=n),
        "cloglog": lambda: np.log(rng.exponential(size=n)),
        "probit": lambda: rng.normal(size=n),
    }[law]()
    y = X @ np.r_[0, np.full(p, 0.5)] + 0.6 * noise
    l, r = np.full(n, -np.inf), np.full(n, np.inf)
    if kind != "end":
        l = y - rng.exponential(1.5, n)
    if kind != "late":
        r = y + rng.exponential(1.5, n)
    if kind == "both":
        # some watched from the start, some in windows without an end
        l = np.where(rng.random(n) < 0.2, -np.inf, l)
        r = np.where(rng.random(n) < 0.2, np.inf, r)
    s, e = y.copy(), y.copy()
    c = rng.random(n) < cens
    e[c] = r[c]
    if rows == "any":
        k, u = rng.integers(0, 5, n), rng.random((2, n))
        a = np.where(np.isfinite(l), l + u[0] * (y - l), y - u[0])
        z = np.where(np.isfinite(r), r - u[1] * (r - y), y + u[1])
        s = np.where(k == 1, l, np.where(k == 2, a, s))
        e = np.where((k == 1) | (k == 2), z, e)
    ends = np.concatenate([v[np.isfinite(v)] for v in (l, s, e, r)])
    low, width = ends.min(), np.ptp(ends)
    out = [(v - low) / width for v in (l, s, e, r)]
    return (X, *out, np.ones(n))


def exact(law, D, at):
    """The log-likelihood at z = x'k + b v (of the log hazard for cloglog), in
    400 digits."""
    X, l, s, e, r, n = D
    b = mpf(float(at[-1]))
    sf, pdf = {
        "logit": (
            lambda z: 1 / (1 + mp.exp(z)),
            lambda z: mp.exp(z) / (1 + mp.exp(z)) ** 2,
        ),
        "cloglog": (
            lambda z: mp.exp(-mp.exp(z)),
            lambda z: mp.exp(z - mp.exp(z)),
        ),
        "probit": (lambda z: mp.erfc(z / mp.sqrt(2)) / 2, mp.npdf),
    }[law]
    out = mpf(0)
    for i in range(len(n)):
        m = sum(mpf(float(a)) * mpf(float(c)) for a, c in zip(X[i], at[:-1]))
        if law == "cloglog":
            m -= mp.log(b)

        def S(v):
            if v == -np.inf:
                return mpf(1)
            return mpf(0) if v == np.inf else sf(m + b * mpf(float(v)))

        if s[i] == e[i]:
            top = b * pdf(m + b * mpf(float(s[i])))
        else:
            top = S(s[i]) - S(e[i])
        out += n[i] * (mp.log(top) - mp.log(S(l[i]) - S(r[i])))
    return float(out)

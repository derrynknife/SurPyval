"""Random rows on the log age: small, with ties, touching ages and heavy
censoring on purpose."""
import numpy as np


def rows(rng):
    kind = rng.integers(4)
    n = int(rng.integers(2, 13))
    y = rng.normal(size=n) if rng.random() < 0.5 else -np.log(rng.exponential(size=n))
    y = np.round(y, 1 if rng.random() < 0.5 else 3) + 0.0
    s, e = y.copy(), y.copy()
    p = [(1, 0, 0, 0), (0.5, 0, 0.5, 0), (0.4, 0.2, 0.2, 0.2), (0, 0.5, 0.5, 0)][kind]
    t = rng.choice(4, n, p=p)
    s[t == 1] = -np.inf
    e[t == 2] = np.inf
    w = np.round(rng.exponential(size=n), 1) + 0.1
    e[t == 3] += w[t == 3]
    return s, e, rng.integers(1, 4, n).astype(float) if rng.random() < 0.4 else np.ones(n)


def ordinary(rng):
    """15 to 60 units, failures and running units, from a law with some tail
    on either side."""
    n = int(rng.integers(15, 61))
    a, b = np.exp(rng.uniform(-1, 3, 2))
    y = np.log(rng.gamma(a, size=n) / rng.gamma(b, size=n))
    y = np.round((y - np.median(y)) / y.std(), 2)
    end = np.where(rng.random(n) < rng.choice([0, 0.3, 0.6]), np.round(rng.normal(0.3, 0.7, n), 2), np.inf)
    s = np.minimum(y, end) + 0.0
    e = np.where(y <= end, s, np.inf)
    return s, e, np.ones(n)


def holds(R):
    """Test 1, and test 2 where every row is pass/fail."""
    s, e, n = R
    if not s.max() > e.min() + 1e-9:
        return False
    if np.any(np.isfinite(s) & np.isfinite(e)):
        return True
    l, r = np.isneginf(s), np.isposinf(e)
    return np.average(e[l], weights=n[l]) > np.average(s[r], weights=n[r]) + 1e-9

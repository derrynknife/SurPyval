"""Looks at the data: the rule for late entry (weibull_direct_late, Theorem 4),
which also does without it, against the guarded product (weibull_direct_looks,
Theorem 7), on samples without late entry. Both start at the plain start and
stop where a look shows |b / best - 1| <= 1e-12 by |b F| <= 1e-12.

    python one_rule.py
"""

import math

import numpy as np
from direct import KINDS
from late import Watched


def ends(some):
    return some.ends()


def plain(some):
    u, n = some.u, some.n
    mean = n @ u / n.sum()
    sd = math.sqrt(n @ (u - mean) ** 2 / n.sum())
    top = n[u == some.M].sum()
    b = min(1.28255 / sd, (1 + math.log(n.sum() / top)) / some.M)
    low, high = ends(some)
    return min(max(b, low), high)


def late_rule(some, most=200):
    low, high = ends(some)
    b, alone = plain(some), False
    for i in range(1, most):
        _, F, slope = some.look(b)
        if abs(b * F) <= 1e-12:
            return b, i
        alone = alone or some.K(b) * abs(F) / slope <= 0.25
        new = b - F / slope
        if not alone:
            was = high / low
            low, high = (b, high) if F <= 0 else (low, b)
            if not (high / low <= math.sqrt(was) and low < new < high):
                new = math.sqrt(low * high)
        b = new
    return b, most


def one_rule(some, budget=10, most=200, start=None):
    """Theorem 5: Halley's step, in log b if a unit is watched from the start
    and in b if not, taken if it stays between the ends and the last look
    halved their range, or, for ``budget`` looks, halved |F|, or |b F|."""
    low, high = ends(some)
    log = some.n0 > 0
    b, last = plain(some) if start is None else start, math.inf
    for i in range(1, most):
        _, F, k2, k3 = some.look3(b)
        size = abs(b * F) if log else abs(F)
        q = some.K(b) * abs(F) / k2
        if (b if log else 1.0) * abs(F) <= 1e-12:
            return b, i
        was = high / low if log else high - low
        low, high = (b, high) if F <= 0 else (low, b)
        new = -1.0
        if log and 1 + b * F > 0:
            m = F + 1 / b
            h, g = math.log(b * m), b * (k2 - b**-2) / m
            g2 = g + b * b * (k3 + 2 / b**3) / m - g * g
            step = 2 * h * (1 + g) / (2 * (1 + g) ** 2 - h * g2)
            new = b * math.exp(-min(max(step, -50), 50))
        elif not log:
            under = 2 * k2 * k2 - F * k3
            new = b - (2 * F * k2 / under if under > 0 else F / k2)
        now = high / low if log else high - low
        halved = now <= (math.sqrt(was) if log else was / 2)
        if q <= 0.25 and not low < new < high:
            new = b - F / k2
        elif q > 0.25 and not (
            low < new < high and (halved or (budget > 0 and size <= last / 2))
        ):
            new = math.sqrt(low * high) if log else (low + high) / 2
        else:
            budget -= not halved
            last = size
        b = new
    return b, most


def moments(some, b):
    w = some.n * np.exp(b * (some.u - some.M))
    m = [w @ some.u**k / w.sum() for k in range(4)]
    return m[1], m[2] - m[1] ** 2, m[3] - 3 * m[2] * m[1] + 2 * m[1] ** 3


def product(some, halley, most=200):
    low, high = ends(some)
    low, last = 1 / some.M, math.inf
    near = some.r / (128 * some.N * high * some.M)
    b = max(plain(some), low)
    for i in range(1, most):
        m, k2, k3 = moments(some, b)
        off = abs(b * m - 1)
        if off <= 1e-12:
            return b, i
        low, high = (b, high) if b * m <= 1 else (low, b)
        new = -1.0
        if m > 0:
            h, g = math.log(b * m), b * k2 / m
            one, two = 1 + g, g + b * b * k3 / m - g * g
            step = 2 * h * one / (2 * one**2 - h * two) if halley else h / one
            new = b * math.exp(-min(max(step, -50), 50))
        if off <= near or (low < new < high and off <= last / 2):
            b, last = new, off
        else:
            b = math.sqrt(low * high)
    return b, most


def told(name, samples):
    looks = []
    for some in samples:
        if some.ends() is None:
            continue
        found = [late_rule(some), one_rule(some), product(some, True)]
        b = [v[0] for v in found]
        assert max(b) / min(b) - 1 < 1e-11, b
        looks.append([v[1] for v in found])
    looks = np.array(looks)
    print(
        f"{name:45s}",
        "median",
        *(f"{v:4.0f}" for v in np.median(looks, 0)),
        "| most",
        *(f"{v:4d}" for v in looks.max(0)),
        "| one rule more than the product by, at most",
        (looks[:, 1] - looks[:, 2]).max(),
    )


if __name__ == "__main__":
    g = np.random.default_rng(24077)
    print("looks: rule of Theorem 4, of Theorem 5, product with Halley's")
    for running in (False, True):
        for name, draw in KINDS.items():
            samples = []
            for _ in range(400):
                n = int(np.exp(g.uniform(np.log(3), np.log(3000))))
                x, failed = draw(g, n), np.ones(n, bool)
                if running:
                    failed = g.random(n) < g.uniform(0.02, 1)
                    failed[:2] = True
                samples.append(Watched(x, failed))
            told(("running, " if running else "") + name, samples)
    for many, early, late in (
        (10_000, 10, 0.1),
        (400, 1, 0.05),
        (1e6, 100, 0.01),
    ):
        x = np.exp([-early, 0, late])
        told(
            f"{many:.0f}: e^-{early}, 1, e^{late}",
            [Watched(x, True, n=[1, many - 2, 1])],
        )
    x, failed = np.exp([0, 0.04519, -0.02092]), [True, True, False]
    told(
        "316 failed, 5,173,836 running before them",
        [Watched(x, failed, n=[315, 1, 5_173_836])],
    )
    some = []
    for _ in range(400):
        r = int(g.integers(2, 6))
        x = np.r_[g.weibull(2, r), 0.9 * g.weibull(2, 3)]
        n = np.r_[np.ones(r), 10 ** g.uniform(0, 6, 3)]
        some.append(Watched(x, np.arange(r + 3) < r, n=n))
    told("few failed, up to a million running", some)
    some = []
    while len(some) < 400:
        k = int(g.integers(3, 12))
        x = g.weibull(g.choice([0.5, 1, 3]), k)
        entry = x * g.uniform(0, 1, k) ** g.choice([1, 0.01])
        entry[: int(g.integers(1, 3))] = 0
        n = np.where(entry > 0, np.round(10 ** g.uniform(0, 7, k)), 1)
        failed = g.random(k) < 0.6
        n[failed] = np.minimum(n[failed], 5)
        if failed.any():
            one = Watched(x, failed, entry, n)
            if one.ends() is not None:
                some.append(one)
    looks = np.array([(late_rule(v)[1], one_rule(v)[1]) for v in some])
    print("few from the start, up to 1e7 late: median", np.median(looks, 0))
    print("    most", looks.max(0), "(Theorem 4, Theorem 5)")

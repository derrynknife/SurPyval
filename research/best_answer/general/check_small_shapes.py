"""The ranges of the special functions, their slopes and second derivatives,
at shapes from 1e-300 to 1 (and some above), against mpmath with 1500 digits.
``python research/best_answer/general/check_small_shapes.py gamma|beta``"""

import sys

import mpmath as mp
import numpy as np

from surpyval.utils import enclosures as en
from surpyval.utils import enclosures_special as es
from surpyval.utils.box_proof import evaluate

mp.mp.dps = 1500
SHAPES = [10.0**-k for k in (300, 250, 200, 160, 155, 154, 153, 120, 104)]
SHAPES += [10.0**-k for k in (103, 102, 77, 52, 30, 16, 8, 3, 1, 0)]
ERRORS = mp.mpf(10) ** -1400


def series(first, ratio):
    total = term = first
    k = 0
    while term > ERRORS * total:
        term *= ratio(k)
        total += term
        k += 1
    return total


def gammainc(a, x):
    total = series(1 / a, lambda n: x / (a + n + 1))
    return a * mp.log(x) - x + mp.log(total) - mp.loggamma(a)


def gammaincc(a, x):
    return mp.log1p(-mp.exp(gammainc(a, x)))


def betainc(a, b, x):
    if x > 0.6:
        return mp.log1p(-mp.exp(betainc(b, a, 1 - x)))
    total = series(mp.mpf(1), lambda k: (a + b + k) * x / (a + 1 + k))
    return (
        a * mp.log(x)
        + b * mp.log(1 - x)
        + mp.log(total)
        - mp.log(a)
        - mp.loggamma(a)
        - mp.loggamma(b)
        + mp.loggamma(a + b)
    )


def compare(name, terms, exact, at):
    """How many of the value, slopes and second derivatives are outside
    their ranges, and how many ranges have no end at all."""
    at = np.array(at, dtype=float)
    d = at.size
    p = [mp.mpf(v) for v in at]
    h = [v * mp.mpf(10) ** -250 for v in p]

    def f(*moves):
        return exact(*(v + m * s for v, m, s in zip(p, moves, h)))

    out = evaluate(terms, at[None], at[None], 2)
    middle = f(*[0] * d)
    pairs = [(out.value[0], middle)]
    for i in range(d):
        e = [int(i == j) for j in range(d)]
        up, down = f(*e), f(*(-v for v in e))
        pairs.append((out.slope[0, i], (up - down) / (2 * h[i])))
        pairs.append((out.bend[0, i, i], (up - 2 * middle + down) / h[i] ** 2))
    if d > 1:
        cross = f(1, 1) - f(1, -1) - f(-1, 1) + f(-1, -1)
        pairs.append((out.bend[0, 0, 1], cross / (4 * h[0] * h[1])))
    bad = loose = 0
    for k, (found, true) in enumerate(pairs):
        lo, hi = float(found.lo), float(found.hi)
        loose += np.isinf(lo) and np.isinf(hi)
        if not (mp.mpf(lo) <= true <= mp.mpf(hi)):
            bad += 1
            print("OUTSIDE", name, at, "part", k, lo, hi, mp.nstr(true, 8))
    return len(pairs), bad, loose


def main(which):
    counts = np.zeros(3, dtype=int)
    if which == "gamma":
        for a in SHAPES + [3.0, 40.0]:
            counts += compare(
                "gammaln", lambda p: en.gammaln(p[0]), mp.loggamma, [a]
            )
            for x in (1e-200, 1e-3, 2.0, 7.0, 60.0):
                for name, mine, exact in (
                    ("P", es.log_gammainc, gammainc),
                    ("Q", es.log_gammaincc, gammaincc),
                ):
                    if name == "Q" and x > 50 and a > 1:
                        continue
                    counts += compare(
                        f"{name} x={x}",
                        lambda p: mine(p[0], en.Iv(x)),
                        lambda s: exact(s, mp.mpf(x)),
                        [a],
                    )
    else:
        some = SHAPES[::3] + [30.0]
        for x in (0.01, 0.5, 0.9):
            for a in some:
                for b in some:
                    counts += compare(
                        f"I x={x}",
                        lambda p: es.log_betainc(p[0], p[1], en.Iv(x)),
                        lambda s, t: betainc(s, t, mp.mpf(x)),
                        [a, b],
                    )
    print(which, "ranges", counts[0], "outside", counts[1], "open", counts[2])


if __name__ == "__main__":
    main(sys.argv[1])

"""The signs of the profile's slope for the data of theorem 6, enclosed: every
step in mpmath's interval arithmetic, so that rounding is bounded.

For one offset ``g`` and ages ``w`` from it, means over the failures:

- Weibull. The best shape is where ``e(b) = 1/b + mean y - mean(w^b y) /
  mean(w^b)``, ``y = log w``, is 0. ``e`` falls with ``b``: a bracket is two
  shapes at which its enclosure is above 0 and below 0. The slope in the offset
  is ``-(b-1) mean(1/w) + b mean(w^(b-1)) / mean(w^b)``, over the bracket.
- LogLogistic. With ``r = tanh((a + b y) / 2)`` the best ``a`` for a ``b`` is
  where ``mean r = 0``, which rises with ``a``. At that ``a``, ``1/b - mean(r y)``
  is the slope of a concave function of ``b``, so it falls. The slope in the
  offset is ``mean((b r + 1) / w)``.
"""
import sys

import mpmath as mp
from mpmath import iv

from exact_failures_two_peaks import slope as rough

mp.mp.dps = 60
iv.dps = 60
WIDE = mp.mpf(10) ** -30


def bracket(sign, middle):
    low, high = middle - WIDE, middle + WIDE
    assert sign(iv.mpf(low)) > 0 > sign(iv.mpf(high))
    return iv.mpf([low, high])


def side(x):
    """1 or -1 where the interval is on one side of 0, else 0."""
    return 1 if x.a > 0 else -1 if x.b < 0 else 0


def total(v):
    out = iv.mpf(0)
    for q in v:
        out += q
    return out


def tanh_half(x):
    # (written with x once, so that the interval does not widen)
    return 1 - 2 / (iv.exp(x) + 1)


def slope(law, ages, counts, g):
    """An enclosure of the slope at the offset ``g``; ages and ``g`` as text."""
    N = sum(counts)
    mean = lambda v: total(c * q for c, q in zip(counts, v)) / N
    w = [iv.mpf(x) - iv.mpf(g) for x in ages]
    assert all(q.a > 0 for q in w)
    y = [iv.log(q) for q in w]
    ym = [mp.mpf(q.mid) for q in y]
    m = lambda v: mp.fsum(c * q for c, q in zip(counts, v)) / N
    # (only where to look: the signs below decide)
    guess = mp.mpf(rough(law, [float(mp.mpf(x) - mp.mpf(g)) for x in ages], counts, 0.0)[1])
    if law == "Weibull":
        def near(b):
            e = [mp.exp(b * q) for q in ym]
            return 1 / b + m(ym) - m([p * q for p, q in zip(e, ym)]) / m(e)
        b = root(near, guess)
        def e(b):
            p = [iv.exp(b * q) for q in y]
            return side(1 / b + mean(y) - mean([s * q for s, q in zip(p, y)]) / mean(p))
        b = bracket(e, b)
        p = [iv.exp(b * q) for q in y]
        return (-(b - 1) * mean([1 / q for q in w]) + b * mean([s / q for s, q in zip(p, w)]) / mean(p)), b
    # A LogLogistic
    last: list = []

    def a_near(b):
        f = lambda a: m([mp.tanh((a + b * q) / 2) for q in ym])
        low, high = -b * max(ym) - 1, -b * min(ym) + 1
        for wide in (mp.mpf(10) ** -15, mp.mpf(10) ** -7):
            if last and f(last[0] - wide) < 0 < f(last[0] + wide):
                low, high = last[0] - wide, last[0] + wide
                break
        last[:] = [bisect(f, low, high)]
        return last[0]
    def near(b):
        a = a_near(b)
        return 1 / b - m([mp.tanh((a + b * q) / 2) * q for q in ym])
    b = root(near, guess)
    def a_of(b, middle, wide):
        f = lambda a: side(mean([tanh_half(iv.mpf(a) + b * q) for q in y]))
        assert f(middle - wide) < 0 < f(middle + wide)
        return iv.mpf([middle - wide, middle + wide])
    def e(b):
        a = a_of(b, a_near(mp.mpf(b.mid)), WIDE / 10**6)
        return side(1 / b - mean([tanh_half(a + b * q) * q for q in y]))
    mid = b
    b = bracket(e, mid)
    a = a_of(b, a_near(mid), WIDE * 1000 * max(1, max(abs(q) for q in ym)))
    return mean([(b * tanh_half(a + b * q) + 1) / s for q, s in zip(y, w)]), b


def bisect(f, low, high):
    """Of a rising ``f``, by secants inside a bracket."""
    return mp.findroot(f, (low, high), solver="anderson", tol=1e-90, maxsteps=200, verify=False)


def root(f, guess):
    low, high = guess * (1 - mp.mpf(10) ** -8), guess * (1 + mp.mpf(10) ** -8)
    return mp.findroot(f, (low, high), solver="anderson", tol=1e-80, maxsteps=60, verify=False)


def untied(ages, counts, step):
    """Each tie spread evenly about its age, ``step`` thousandths apart."""
    out = []
    for x, n in zip(ages, counts):
        for i in range(n):
            k = 10000 * mp.mpf(x) + 5 * step * (2 * i - n + 1)
            out.append(mp.nstr(k / 10000, 12))
    assert len(set(out)) == sum(counts)
    return out, [1] * len(out)


DATA = {
    "Weibull": (["10", "11", "17.6", "21.6"], [1, 66, 93, 45], ["-306", "6.37", "9.69", "9.993"]),
    "LogLogistic": (["10", "11", "33.3", "64.3"], [1, 66, 138, 21], ["-306", "-1.4", "9.87", "9.9989"]),
}

if __name__ == "__main__":
    for law in sys.argv[1:] or DATA:
        ages, counts, at = DATA[law]
        for name, (x, n) in (("tied", (ages, counts)), ("no ties", untied(ages, counts, 1))):
            print(law, name, len(set(x)), "different ages, from", min(x, key=float), "to", max(x, key=float))
            for g in at:
                s, b = slope(law, x, n, g)
                print("  offset %-8s slope in [%s, %s]  shape %s" % (g, mp.nstr(mp.mpf(s.a), 18), mp.nstr(mp.mpf(s.b), 18), mp.nstr(mp.mpf(b.mid), 8)), {1: "+", -1: "-", 0: "NOT SETTLED"}[side(s)], flush=True)

"""Weibull and LogLogistic with an offset, exact failures only: data with two
peaks (how_many_peaks.md, theorem 6). Whole counts. The profile's slope in 60
digits, at offsets between which it changes sign."""
import mpmath as mp
import numpy as np
from scipy.optimize import brentq

mp.mp.dps = 60


def slope(law, ages, counts, g, digits=False):
    """Of the profile in the offset ``g``, a unit, times the distance to the
    first age; and the shape there."""
    if not digits:
        w = np.asarray(ages, float) - g; n = np.asarray(counts, float); n = n / n.sum(); y = np.log(w)
        if law == "Weibull":
            def e1(b):
                e = np.exp(b * (y - y.max())); return 1 / b + n @ y - (n * e) @ y / (n @ e)
            b = brentq(e1, 1e-3, 1e4, xtol=1e-14); e = np.exp(b * (y - y.max()))
            return w.min() * (-(b - 1) * (n @ (1 / w)) + b * (n * e) @ (1 / w) / (n @ e)), b
        def a_of(b): return brentq(lambda a: n @ np.tanh((a + b * y) / 2), -b * y.max() - 1, -b * y.min() + 1, xtol=1e-14)
        b = brentq(lambda b: 1 / b - n @ (np.tanh((a_of(b) + b * y) / 2) * y), 1e-3, 1e4, xtol=1e-14)
        r = np.tanh((a_of(b) + b * y) / 2); return w.min() * (n @ ((b * r + 1) / w)), b
    w = [mp.mpf(x) - g for x in ages]; N = mp.mpf(sum(counts)); n = [c / N for c in counts]; y = [mp.log(q) for q in w]
    E = lambda f: mp.fsum(p * q for p, q in zip(n, f))
    b0 = slope(law, [float(x - g) for x in map(mp.mpf, ages)], counts, 0.0)[1]
    if law == "Weibull":
        e1 = lambda b: 1 / b + E(y) - E([q**b * l for q, l in zip(w, y)]) / E([q**b for q in w])
        b = mp.findroot(e1, b0); m = E([q**b for q in w])
        return -(b - 1) * E([1 / q for q in w]) + b * E([q ** (b - 1) for q in w]) / m, b
    def eqs(a, b):
        r = [mp.tanh((a + b * l) / 2) for l in y]; return E(r), 1 / b - E([p * l for p, l in zip(r, y)])
    yy = np.array([float(l) for l in y]); nn = np.array([float(c) for c in n])
    a0 = brentq(lambda a: nn @ np.tanh((a + b0 * yy) / 2), -b0 * yy.max() - 1, -b0 * yy.min() + 1)
    a, b = mp.findroot(eqs, (a0, b0)); return E([(b * mp.tanh((a + b * l) / 2) + 1) / q for l, q in zip(y, w)]), b


def turns(law, ages, counts, lo=-14, hi=1.5, k=1500):
    v = 10.0 ** np.linspace(hi, lo, k); s = []
    for q in v:
        s.append(slope(law, np.asarray(ages, float) - ages[0] + q, counts, 0.0)[0])
    s = np.array(s); i = np.flatnonzero(s[1:] * s[:-1] < 0)
    return [("peak" if s[j] > 0 else "dip", float(v[j]), float(v[j + 1])) for j in i]


DATA = {
    "Weibull": ([10, 11, 17.6, 21.6], [1, 66, 93, 45]),
    "LogLogistic": ([10, 11, 33.3, 64.3], [1, 66, 138, 21]),
}

if __name__ == "__main__":
    for law, (ages, counts) in DATA.items():
        found = turns(law, ages, counts, -9, 2.7, 400)
        print(law, ages, counts)
        for kind, a, b in found:
            print("  %s between the offsets %.9g and %.9g" % (kind, ages[0] - a, ages[0] - b))
        at = [ages[0] + mp.mpf(10) ** 2.5 * -1] + [ages[0] - mp.sqrt(mp.mpf(p[1]) * q[1]) for p, q in zip(found, found[1:])]
        at.append(ages[0] - mp.mpf(found[-1][2]) / 10)
        for g in at:
            m, b = slope(law, ages, counts, g, True)
            print("  offset %-22s slope %-24s shape %s" % (mp.nstr(g, 12), mp.nstr(m, 15), mp.nstr(b, 8)))

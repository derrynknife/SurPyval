"""Data on which a Normal likelihood with windows has two peaks, shown with interval arithmetic (mpmath.iv).

In (b, c), z = b y + c, b = 1 / sigma. For each sample: two points A and C, and a line b = b2 between them on which the
log-likelihood is everywhere below both. For a fixed b it is concave in c (Lemma 5 of one_peak_with_windows.md), so four points bound it on the whole line:
with c1 < c2 < c3 < c4, rising from c1 to c2 and falling from c3 to c4, it is highest between c1 and c4, and there at most
f(c2) + (f(c2) - f(c1)) (c4 - c2) / (c2 - c1) right of c2, and f(c2) + |f(c2) - f(c3)| (c2 - c1) / (c3 - c2) left of it."""
from mpmath import iv, mp, mpf
iv.dps = 30
one = iv.mpf(1)
def Phi(z):  # an enclosure of the normal's chance below z, from its (rising) ends
    def at(x, up):
        with mp.workdps(40):
            v = mp.ncdf(x); e = abs(v) * mpf(10) ** -25
            return v + e if up else v - e
    z = iv.mpf(z)
    return iv.mpf([at(mpf(z.a), False), at(mpf(z.b), True)])
S = lambda z: Phi(-iv.mpf(z))
L0 = iv.log(2 * iv.pi) / 2
def ll(rows, b, c):
    t = iv.mpf(0)
    for kind, l, r, tl, n in rows:
        z = lambda x: b * x + c
        if kind == "exact": v = iv.log(b) - z(l) ** 2 / 2 - L0
        elif kind == "by": v = iv.log(Phi(z(r)))
        else:
            zl, zr = z(l), z(r)
            p = S(zl) - S(zr) if mpf(zl.a) > 0 else Phi(zr) - Phi(zl)
            v = iv.log(p)
        if tl is not None: v = v - iv.log(S(z(tl)))
        t += n * v
    return t

SAMPLES = [
    ("12 failures at 26 seen from 13 on, 52 found failed by 25", [("exact", 26, 0, 13, 12), ("by", 0, 25, None, 52)],
     ("23.72", "1.51"), ("-79", "37"), ("6", ["17.8", "17.9", "18.0", "18.1"])),
    ("3 failures at 79 seen from 67 on, 30 in (20, 78] seen from 10 on", [("exact", 79, 0, 67, 3), ("in", 20, 78, 10, 30)],
     ("52.90", "12.65"), ("75.5", "1.87"), ("4.1", ["71.8", "71.9", "72.0", "72.1"])),
]
if __name__ == "__main__":
    for name, rows, A, C, (s2, mus) in SAMPLES:
        def at(mu, sg):
            sg = iv.mpf(sg); return ll(rows, one / sg, -iv.mpf(mu) / sg)
        a, c = at(*A), at(*C)
        # c = -mu / sigma falls in mu: the order is turned round
        cs = [-iv.mpf(m) / iv.mpf(s2) for m in reversed(mus)]
        v = [at(m, s2) for m in reversed(mus)]
        assert v[1] > v[0] and v[2] > v[3]
        top = v[1] + (v[1] - v[0]) * (cs[3] - cs[1]) / (cs[1] - cs[0])
        left = v[1] + abs(v[1] - v[2]) * (cs[1] - cs[0]) / (cs[2] - cs[1])
        assert left < a and left < c
        top = iv.mpf([min(top.a, left.a), max(top.b, left.b)])
        assert top < a and top < c
        lo = lambda q: mp.nstr(mpf(q.a), 8)
        print(name); print("  at", A, ">=", lo(a), "| at", C, ">=", lo(c), "| on sigma =", s2, "<=", mp.nstr(mpf(top.b), 8))

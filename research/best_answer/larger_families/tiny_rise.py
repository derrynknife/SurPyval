"""A rise from B that doubles cannot show: seed 182 of the first run of the
GeneralizedGamma test (generator seed 20261225), in 700 digits."""
import mpmath as mp

mp.mp.dps = 700
INF = mp.inf
R = [(.8, .8), (-INF, -.2), (.4, .4), (-INF, -1.4), (0, INF), (1.1, 1.1),
     (1.4, 1.6), (.1, .1), (-INF, -.9), (1.3, 1.3), (-INF, -.4), (.6, .6)]
R = [tuple(mp.mpf(repr(v)) if not isinstance(v, mp.mpf) else v for v in r) for r in R]


def cut(m, r):
    F = lambda y: mp.exp(min(r * (y - m), 0)) if abs(y) != INF else mp.mpf(y > 0)
    return sum(mp.log(r) + r * (s - m) if s == e else mp.log(F(e) - F(s)) for s, e in R)


def member(m, r, k):
    z = lambda y: r / k * (y - m)
    P = lambda y: mp.gammainc(k, 0, mp.exp(z(y)), regularized=True) if abs(y) != INF else mp.mpf(y > 0)
    return sum(
        mp.log(r) - mp.loggamma(k + 1) + k * z(s) - mp.exp(z(s)) if s == e else mp.log(P(e) - P(s))
        for s, e in R
    )


m, r = mp.mpf("1.5975341779763755232809148507"), mp.mpf("0.52077626853368362048008017987")
for _ in range(12):
    g = [mp.diff(cut, (m, r), (1, 0)), mp.diff(cut, (m, r), (0, 1))]
    a, b, d = (mp.diff(cut, (m, r), v) for v in ((2, 0), (1, 1), (0, 2)))
    D = a * d - b * b
    m, r = m - (d * g[0] - b * g[1]) / D, r - (a * g[1] - b * g[0]) / D
B = cut(m, r)
print("best power law cut off: m", mp.nstr(m, 12), "r", mp.nstr(r, 12), "B", mp.nstr(B, 15), "slope", mp.nstr(max(map(abs, g)), 3))
for k in ("1e-2", "1e-3", "3e-4", "2e-4", "1.5e-4"):
    k = mp.mpf(k)
    print("k", mp.nstr(k, 3), "L - B", mp.nstr(member(m - mp.loggamma(k + 1) / r, r, k) - B, 5))

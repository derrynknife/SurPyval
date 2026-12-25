"""The inequality of part 1 that would prove one peak for the LogNormal and the Normal without covariates, at many points, in 60 digits."""
import mpmath as mp
mp.mp.dps = 60; m = mp.mpf
def G(v): H = mp.npdf(v)/(mp.erfc(v/mp.sqrt(2))/2); return H-v
def sand(v0, vs):
    g = G(v0); g1 = g*g+v0*g-1; a = v0+1/g; g2 = 2*g*g1+g+v0*g1; u = v0-a; q = 1-u*u*g1; q1 = -2*u*g1-u*u*g2
    al, be = mp.lu_solve(mp.matrix([[g, 1+v0*g], [g1, g+v0*g1]]), mp.matrix([-q, -q1])); r = []
    for v in vs:
        h = G(v); h1 = h*h+v*h-1; u = v-a; q = 1-u*u*h1; t = 1+u*h; w = al*h+be*(1+v*h); d = (v-v0)**2; r.append(((w+q)/d, (t*t-q-w)/d))
    return r
lo = hi = 9; n = 0
for i in range(-60, 121):
    v0 = m(i)/6; vs = [m(j)/5+m(1)/37 for j in range(-60, 151)]
    for v, (x, y) in zip(vs, sand(v0, vs)): lo = min(lo, x); hi = min(hi, y); n += 1
print(n, 'points; each side over (v - v0)^2, least:', mp.nstr(lo, 8), mp.nstr(hi, 8))

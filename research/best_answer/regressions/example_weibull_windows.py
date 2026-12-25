"""Part 6: L falls away from the best limit law, and yet there's a maximum. Failures at 9, 15, 20, 24 that would only be known of by 37, and units still running at 17 and 22, all from new.
The likelihood of log age for a Weibull (shape b, scale a) in 50 digits, on its own"""
import mpmath as mp
import weibull_windows as ww
mp.mp.dps = 50; F, R, end = (9, 15, 20, 24), (17, 22), 37
def L(b, k):                                                                     # hazard per unit of log age: exp(k) age^b
    H = lambda x: mp.exp(k)*mp.mpf(x)**b/b; return sum(k+b*mp.log(x)-H(x)-mp.log(-mp.expm1(-H(end))) for x in F)-sum(H(x) for x in R)
limit = lambda b: sum(b*mp.log(x)-mp.log(mp.mpf(end)**b/b) for x in F)
b0 = mp.findroot(lambda b: mp.diff(limit, b), 1.7); B = limit(b0); D = sum(mp.mpf(end)**b0/b0/2-mp.mpf(x)**b0/b0 for x in F)-sum(mp.mpf(x)**b0/b0 for x in R)
print("best limit law: b", mp.nstr(b0, 10), "B", mp.nstr(B, 12), "; D there", mp.nstr(D/(mp.mpf(end)**b0/b0), 6), "of one window's integral")
for k in (-60, -12, -10, -9): print("   L at that b, k", k, "less B:", mp.nstr(L(b0, mp.mpf(k))-B, 6))
best = lambda b: max(L(b, mp.mpf(k)/20) for k in range(-600, 0))
print("   highest L less B by shape:", *("%.1f: %s," % (x, mp.nstr(best(mp.mpf(x))-B, 4)) for x in (1.2, 1.5, 2, 2.5, 3, 3.5, 4, 5)))
b, k = mp.findroot(lambda b, k: (mp.diff(L, (b, k), (1, 0)), mp.diff(L, (b, k), (0, 1))), max(((x/mp.mpf(20), k/mp.mpf(20)) for x in range(60, 80) for k in range(-300, -100)), key=lambda q: L(*q))); h = mp.matrix([[mp.diff(L, (b, k), v) for v in row] for row in (((2, 0), (1, 1)), ((1, 1), (0, 2)))])
print("a maximum at shape", mp.nstr(b, 10), "scale", mp.nstr((b*mp.exp(-k))**(1/b), 10), "L", mp.nstr(L(b, k), 12), "L less B", mp.nstr(L(b, k)-B, 8), "; curved down both ways:", bool(h[0, 0] < 0 and mp.det(h) > 0))
un = [(1, x, None, end, 0) for x in F]+[(0, x, None, None, 0) for x in R]; print("groups():", ww.groups(un, True, tol=1e-6))

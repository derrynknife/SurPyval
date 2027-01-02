from mpmath import *

mp.dps = 50
G = lambda t: loggamma(1 + 2 * t) - 2 * loggamma(1 + t)
G1 = lambda t: psi(0, t + mpf(1) / 2) - psi(0, t + 1) + 2 * log(2)


def solve(c):  # reference
    lo, hi = mpf(0), mpf(1)
    while G(hi) < c:
        hi *= 2
    for _ in range(170):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if G(m) < c else (lo, m)
    return (lo + hi) / 2


worst = [mpf(0)] * 8
mono = True
q = 0
for e in range(-60, 29):
    c = mpf(10) ** (mpf(e) / 10)
    ts = solve(c)
    t = max(sqrt(6 * c) / pi, c / (2 * log(2)))
    for k in range(7):
        d = 1 - t / ts
        worst[k] = max(worst[k], d)
        if d < -mpf(10) ** -30:
            mono = False
        if k and dprev > 0:
            q = max(q, d / (dprev**2 / (2 - dprev)))
        dprev = d
        g = G(t)
        t = t + 2 * sqrt(g) * (sqrt(c) - sqrt(g)) / G1(t)
print(
    "Weibull 1-t/t* after k steps",
    [nstr(x, 4) for x in worst],
    "one way",
    mono,
    "ratio to proven",
    nstr(q, 4),
)
bound = mpf(1) / 2
b = [bound]
for _ in range(6):
    bound = bound**2 / (2 - bound)
    b.append(bound)
print("proven", [nstr(x, 3) for x in b])
# loglogistic: P(s)=1-w cot w, s=w^2
P = lambda s: 1 - sqrt(s) * cot(sqrt(s))
P1 = lambda s: diff(P, s)
worst = [mpf(0)] * 7
q = 0
mono = True
for i in range(1, 200):
    p = mpf(i) / 200 if i < 190 else 1 - mpf(10) ** (-(i - 189) * 1.3)
    lo, hi = mpf(0), pi**2 / 4
    for _ in range(170):
        m = (lo + hi) / 2
        lo, hi = (m, hi) if P(m) < p else (lo, m)
    ss = (lo + hi) / 2
    s = min(3 * p, pi**2 / 4)
    for k in range(6):
        d = s / ss - 1
        worst[k] = max(worst[k], d)
        mono &= d > -mpf(10) ** -30
        if k and dprev > 1e-20:
            q = max(q, d / (dprev**2 / 3))
        dprev = d
        s = s - (P(s) - p) / P1(s) if s > 1e-40 else s
print(
    "LogLogistic s/s*-1",
    [nstr(x, 4) for x in worst],
    mono,
    "ratio",
    nstr(q, 4),
)

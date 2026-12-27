from mpmath import *

mp.dps = 40
G = lambda t: loggamma(1 + 2 * t) - 2 * loggamma(1 + t)
for t in (mpf(".1"), mpf(".5"), mpf(".9")):
    s = log1p(t * t / (1 + 2 * t)) + nsum(
        lambda k: (-1) ** int(k)
        * (zeta(k) - 1)
        * (mpf(2) ** k - 2)
        / k
        * t**k,
        [2, inf],
    )
    print(nstr(G(t) - s, 3))
    print(
        nstr(
            diff(G, t, 2)
            - quad(
                lambda s: s * exp(-(t + 0.5) * s) / (1 + exp(-s / 2)),
                [0, 5, 20, 80, 200],
            ),
            3,
        )
    )
    # rest bound
    K = 12
    rest = nsum(
        lambda k: (-1) ** int(k)
        * (zeta(k) - 1)
        * (mpf(2) ** k - 2)
        / k
        * t**k,
        [K + 1, inf],
    )
    print(abs(rest) <= 2 * t ** (K + 1) / (1 - t))
P = lambda s: 1 - sqrt(s) * cot(sqrt(s))
for s in (mpf(".3"), mpf(2)):
    r = s / pi**2
    print(
        nstr(
            P(s)
            - (
                2 * r / (1 - r)
                + 2 * nsum(lambda k: (zeta(2 * k) - 1) * r**k, [1, inf])
            ),
            3,
        ),
        nstr(diff(P, s, 2) / (2 * diff(P, s) / (pi**2 - s)), 5),
    )
print(
    nstr(diff(P, pi**2 / 4 - mpf(10) ** -12), 8),
    all(zeta(2 * k) - 1 <= 3 * mpf(4) ** -k for k in range(1, 40)),
)
# start/root minimum; shape near 2
m = min(
    max(sqrt(6 * G(t)) / pi, G(t) / (2 * log(2))) / t
    for t in [mpf(i) / 200 for i in range(1, 2000)]
)
print("least start", nstr(m, 5))
q = mpf("1e-4")
ss = findroot(lambda s: P(s) - (1 - q), pi**2 / 4 - 2 * q)
print(nstr((pi / sqrt(ss) - 2) / q, 8), nstr(8 / pi**2, 8))

"""The plan of no_integrals.md, tried on a grid in double precision. It proves nothing.

    python no_integrals.py        (seconds)

For each e and sigma: how far to the right the left side reaches (zl), where the
right side begins (zr), the c of B, the place of the least E and that value.
"""

import numpy as np
from scipy.special import digamma, polygamma

Z = np.linspace(-14, 10, 24001)
DZ = Z[1] - Z[0]
KEEP = (Z > -12) & (Z < 8)
ZZ = Z[KEEP][::6]
ROOM = 0.05


def shape(e):
    if e == 0:
        t, Q, P, ell, S = 1 + 0 * Z, Z, Z * Z / 2, 0.5, 0.5
    else:
        t = np.exp(e * Z)
        Q, P, k = (t - 1) / e, (t - 1 - e * Z) / e**2, 1 / e**2
        ell = k * (np.log(k) - digamma(k))
        S = k * k * polygamma(1, k) - k
    out = {n: v[KEEP][::6] for n, v in dict(P=P, Q=Q, t=t).items()}
    return dict(out, e=e, ell=ell, S=S)


def tilt(T, s, place, least):
    """a and b with the least value of E, which is at z = -place."""
    e = T["e"]
    q = place if e == 0 else np.expm1(e * place) / e
    g = -q * q / 2 if e == 0 else np.log1p(e * q) / e**2 - q / e
    a = (s * s + T["S"] - least) / (T["ell"] - g)
    return a, a * q


def reach(T, s, a, b, c):
    P, Q, t, e = T["P"], T["Q"], T["t"], T["e"]
    E = s * s + T["S"] - a * T["ell"] + a * P + b * Q
    om, N = P - T["ell"] + s * Q, -Q
    with np.errstate(all="ignore"):
        beta = s * t / N - 1
        v, d = om - beta, 2 * N * N + c
        slope_v = N * beta - s * e * t / N - s * t * t / N**2
        B = N * v * v / d
        slope_B = (2 * N * v * slope_v - t * v * v) / d + B * 4 * N * t / d
        left = om**2 - E - slope_B - N * B >= ROOM * (1 + om**2)
    zl = ZZ[np.argmin(left | (ZZ < -9))]
    u = (2 * Q + np.sqrt(Q * Q + 6 * e * Q + 6 + 3.6 * e)) / 3
    u0 = np.sqrt(6 + 3.6 * e) / 3
    H = np.where(ZZ < 0, 1 / (np.exp(P) / u0 - ZZ), u)
    r = np.sqrt(E)
    up = (2 * r * (Q + s * t) + a * Q + b * t) / (2 * E)
    down = (a * Q + b * t - 2 * r * (Q + s * t)) / (2 * E)
    near = 0.5 * (1 + Q * (H - Q)) - e * (0.3 * Q - 0.01)
    gain = np.where(ZZ < 0, 0.5 + 0.01 * e, np.minimum(1, near))
    high, low = gain + s * (H - Q), np.where(ZZ < 0, -P, 0)
    bad = (H >= (1 - ROOM) * up) & (high > (1 - ROOM) * r)
    bad |= (H >= (1 - ROOM) * down) & (low < -r)
    zr = ZZ[len(ZZ) - 1 - np.argmax(bad[::-1])] if bad.any() else -9.0
    return zl, zr


if __name__ == "__main__":
    for e in (0, 0.2, 0.45, 0.7071):
        T = shape(e)
        for s in (0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1, 1.5, 2, 3, 5, 10):
            best = (-99.0,)
            for c in (2, 3):
                for place in np.linspace(0.4 * s + 0.5, 1.7 * s + 1.1, 12):
                    zl, zr = reach(T, s, *tilt(T, s, place, 0.02), c)
                    best = max(best, (zl - zr, zl, zr, c, place))
            print(e, s, *(round(float(x), 2) for x in best))

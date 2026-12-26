"""Ranges of the functions against mpmath: random boxes and nasty ones."""

import sys

sys.path.insert(0, ".")
import numpy as np, mpmath as mp, collections, itertools
from surpyval.utils import enclosures as en
from surpyval.utils.enclosures import Iv, Jet

seed = int(sys.argv[1])
names = sys.argv[2].split(",")
mp.mp.dps = 60


def lr(j):
    def f(y):
        if abs(y) < mp.mpf("1e-8"):
            return mp.fsum(
                (-1) ** k * mp.ff(k, j) / mp.mpf(k + 1) * y ** (k - j)
                for k in range(j, j + 10)
            )
        v = mp.log1p(y) / y
        if j == 0:
            return v
        d = (1 / (1 + y) - v) / y
        return d if j == 1 else (-1 / (1 + y) ** 2 - 2 * d) / y

    return f


def er(j):
    def f(y):
        if abs(y) < mp.mpf("1e-8"):
            return mp.fsum(
                (-1) ** k * mp.ff(k, j) / mp.factorial(k + 1) * y ** (k - j)
                for k in range(j, j + 10)
            )
        v = -mp.expm1(-y) / y
        if j == 0:
            return v
        d = (mp.exp(-y) - v) / y
        return d if j == 1 else (-mp.exp(-y) - 2 * d) / y

    return f


def l1me(x):
    return mp.log(-mp.expm1(-x)) if x < 1 else mp.log1p(-mp.exp(-x))


def R(t):  # Mills, t>=0
    if t < 40:
        return (
            mp.erfc(t / mp.sqrt(2))
            / 2
            * mp.sqrt(2 * mp.pi)
            * mp.exp(t * t / 2)
        )
    s = 1 / t
    term = 1 / t
    for k in range(1, 25):
        term *= -(2 * k - 1) / (t * t)
        s += term
    return s


def lphi(z):
    return -z * z / 2 - mp.log(2 * mp.pi) / 2


def ln(z):
    return (
        lphi(z) + mp.log(R(-z)) if z < 0 else mp.log1p(-mp.exp(lphi(z)) * R(z))
    )


def haz(z):
    return (
        1 / R(-z) if z < 0 else mp.exp(lphi(z)) / (1 - mp.exp(lphi(z)) * R(z))
    )


def hb(z):
    if z < -40:
        t = -z
        f = t
        for k in range(400, 1, -1):
            f = t + k / f
        return -haz(z) / f
    return -haz(z) * (haz(z) + z)


F = {
    "exp": (en.exp, (mp.exp,) * 3, None),
    "expm1": (en.expm1, (mp.expm1, mp.exp, mp.exp), None),
    "log": (en.log, (mp.log, lambda x: 1 / x, lambda x: -1 / x**2), 0),
    "log1p": (
        en.log1p,
        (mp.log1p, lambda x: 1 / (1 + x), lambda x: -1 / (1 + x) ** 2),
        -1,
    ),
    "log1mexp": (
        en.log1mexp,
        (
            l1me,
            lambda x: 1 / mp.expm1(x),
            lambda x: 1 / (mp.expm1(x) * mp.expm1(-x)),
        ),
        0,
    ),
    "softplus": (
        en.softplus,
        (
            lambda x: (
                mp.log1p(mp.exp(x)) if x < 0 else x + mp.log1p(mp.exp(-x))
            ),
            lambda x: 1 / (1 + mp.exp(-x)),
            lambda x: mp.exp(-abs(x)) / (1 + mp.exp(-abs(x))) ** 2,
        ),
        None,
    ),
    "log_ndtr": (en.log_ndtr, (ln, haz, hb), None),
    "gammaln": (
        en.gammaln,
        (
            lambda x: mp.loggamma(x),
            lambda x: mp.digamma(x),
            lambda x: mp.psi(1, x),
        ),
        0,
    ),
    "log1p_ratio": (en.log1p_ratio, tuple(lr(j) for j in range(3)), -1),
    "exp_ratio": (en.exp_ratio, tuple(er(j) for j in range(3)), None),
    "inverse": (
        lambda j: j.inverse(),
        (lambda x: 1 / x, lambda x: -1 / x**2, lambda x: 2 / x**3),
        None,
    ),
    "square": (
        lambda j: j.square(),
        (lambda x: x * x, lambda x: 2 * x, lambda x: mp.mpf(2)),
        None,
    ),
}
T = 5e-324
S = [
    0.0,
    T,
    3 * T,
    1e-310,
    2.3e-308,
    1e-200,
    1e-160,
    1e-17,
    1e-9,
    1e-3,
    1 / 16,
    np.nextafter(1 / 16, 1),
    0.5,
    0.69,
    0.6900000000000001,
    1 - 2**-53,
    1.0,
    1.4616321449683622,
    1.4616321449683625,
    2.0,
    np.nextafter(2, 0),
    11.999999999999998,
    12.0,
    37.6,
    38.5,
    700.0,
    709.782712893384,
    709.79,
    744.0,
    746.0,
    1e8,
    1e17,
    1e100,
    1e150,
    1.1e150,
    1e155,
    1e300,
    1.7976931348623157e308,
]
S = np.array(
    sorted(set(S + [-s for s in S] + [-1 + 2**-53, -1 - 2**-52, -1 + 1e-9]))
)
rng = np.random.default_rng(seed)


def draw(n):
    k = rng.integers(0, 4, n)
    return np.choose(
        k,
        [
            rng.choice(S, n),
            rng.normal(size=n) * 3,
            rng.choice([-1, 1], n) * np.exp(rng.uniform(-40, 8, n)),
            -1 + np.exp(rng.uniform(-30, 1, n)),
        ],
    )


for name in names:
    f, ex, dom = F[name]
    big = 1e15 if name == "gammaln" else np.inf
    a, b = draw(700), draw(700)
    q = rng.integers(0, 4, 700)
    b = np.where(
        q == 0,
        a,
        np.where(q == 1, a + np.abs(a) * 1e-6 * rng.uniform(size=700), b),
    )
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    with np.errstate(all="ignore"):
        o = f(Jet(Iv(lo, hi), {0: Iv(1.0)}))
    parts = [o.v, o.g[0], o.h[0, 0]]
    bad = collections.defaultdict(list)
    n = err = 0
    for i in range(700):
        L, H = mp.mpf(lo[i].item()), mp.mpf(hi[i].item())
        pts = [L, H, (L + H) / 2] + [
            L + (H - L) * mp.mpf(u.item()) for u in rng.uniform(size=2)
        ]
        pts += [
            mp.mpf(float(s)) for s in rng.choice(S, 4) if lo[i] <= s <= hi[i]
        ]
        if dom is not None:
            pts += [
                dom + (H - dom) * mp.mpf(10) ** (-int(e))
                for e in rng.integers(0, 30, 3)
                if L < dom < H
            ]
        for x in pts:
            if dom is not None and x <= dom or name == "inverse" and x == 0:
                continue
            if abs(x) > 1e15 and name in ("gammaln",):
                continue
            for j in range(3):
                try:
                    v = ex[j](x)
                except Exception as e:
                    err += 1
                    continue
                n += 1
                l, h = float(np.broadcast_to(parts[j].lo, 700)[i]), float(
                    np.broadcast_to(parts[j].hi, 700)[i]
                )
                if not (mp.mpf(l) <= v <= mp.mpf(h)):
                    bad[j].append(
                        (lo[i], hi[i], mp.nstr(x, 8), l, mp.nstr(v, 20), h)
                    )
    print(
        name,
        seed,
        "checked",
        n,
        "errors",
        err,
        "missed",
        {j: len(b) for j, b in bad.items()},
        flush=True,
    )
    for j, b in bad.items():
        for r in b[:5]:
            print("   order", j, *r)

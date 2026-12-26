import numpy as np, mpmath as mp, sys

mp.mp.prec = 140
rng = np.random.default_rng(7)
n = 40000
D = np.array([5e-324, 1e-320, 1e-310, 2.2e-308, 2.3e-308])
g = {
    "exp": np.r_[
        rng.uniform(-745.2, 709.78, n),
        rng.uniform(-746, -708, n),
        rng.normal(size=n),
        D,
        -D,
    ],
    "expm1": np.r_[
        rng.uniform(-40, 709.78, n),
        rng.choice([-1, 1], n) * np.exp(rng.uniform(-745, 3, n)),
        D,
        -D,
    ],
    "log": np.r_[
        np.exp(rng.uniform(-744, 709, n)),
        1 + rng.normal(size=n) * 1e-3,
        1 + rng.integers(-99, 99, n) * 2.0**-52,
        rng.uniform(0, 3, n),
        D,
    ],
    "log1p": np.r_[
        np.exp(rng.uniform(-744, 709, n)),
        -np.exp(rng.uniform(-744, 0, n)),
        -1 + np.exp(rng.uniform(-36, 0, n)),
        D,
        -D,
    ],
}
for k, x in g.items():
    if k == "log1p":
        x = x[x > -1]
    for lab, y in (
        ("array", getattr(np, k)(x)),
        ("strided", getattr(np, k)(np.repeat(x, 3)[::3])),
    ):
        w = 0
        at = 0
        ab = 0
        for a, b in zip(x.tolist(), y.tolist()):
            e = getattr(mp, k)(mp.mpf(a))
            d = abs(mp.mpf(b) - e)
            if abs(b) < 2.3e-308:
                ab = max(ab, float(d / mp.mpf(5e-324)))
            else:
                r = float(d / abs(e) * 2**52)
                if r > w:
                    w, at = r, a
        print(
            k,
            lab,
            "worst relative error in 2^-52:",
            round(w, 3),
            "at",
            at,
            "| denormal results, units of 5e-324:",
            round(ab, 2),
        )
mp.mp.dps = 40
print(
    mp.log(2),
    mp.log(2 * mp.pi) / 2,
    mp.mpf(0.6931471805599453) < mp.log(2) < mp.mpf(0.6931471805599454),
    mp.mpf(0.9189385332046727)
    < mp.log(2 * mp.pi) / 2
    < mp.mpf(0.9189385332046728),
)
r = mp.findroot(mp.digamma, 1.4616)
print(
    mp.mpf(1.4616321449683622) < r < mp.mpf(1.4616321449683625),
    mp.mpf(-0.1214862905358497) < mp.loggamma(r),
)

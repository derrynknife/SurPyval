"""Three kinds of fit with a Gompertz baseline that are "unverified" in some
units of age (dev at 9df4b9f57, and with #2373 mended): a sample of each.
The samples are those of the review of #2373 (seeds [9090, s])."""

import warnings

import numpy as np

import surpyval as sp

warnings.simplefilter("ignore")
UNITS = (1.0, 1e-3, 0.05, 300.0, 1e4, 1e6)
SHOW = {}


def sample(s):
    r = np.random.default_rng([9090, s])
    g = np.repeat(np.arange(20), 3)
    th = 0.5 if s % 2 else 0.1
    u = r.gamma(1 / th, th, 20)[g]
    Z = r.normal(size=(60, 1))
    a = [0.1, 0.04, -0.02, 0.1][s % 4]
    E = r.exponential(1, 60) / (u * 0.03 * np.exp(0.5 * Z[:, 0]))
    arg = 1 + a * E
    y = np.where(arg > 0, np.log(np.maximum(arg, 1e-300)) / a, 1e9)
    return np.minimum(y, 60.0), (y > 60.0).astype(int), Z, g


def models(x, c, Z, g):
    G = sp.Gompertz
    return {
        "Frailty(Gompertz), penalizer=0.1": lambda k: sp.Frailty(G).fit(
            x * k, Z=Z, c=c, groups=g, penalizer=0.1
        ),
        "AH(Gompertz)": lambda k: sp.AH(G).fit(x * k, Z=Z, c=c),
        "Gompertz, lfp=True": lambda k: G.fit(x * k, c=c, lfp=True),
    }


def level(m, d, k):
    v = getattr(m, "_neg_ll", None)
    v = m.neg_ll if v is None else v
    return -float(v() if callable(v) else v) + d * np.log(k)


for s in range(16):
    data = sample(s)
    for name, fit in models(*data).items():
        rows = []
        for k in UNITS:
            m = fit(k)
            rows.append((k, level(m, np.sum(data[1] == 0), k), m.maximum, m))
        top = max(v for _, v, _, _ in rows)
        for k, v, label, m in rows:
            if label == "unverified":
                print(
                    f"{name}: s={s}, unit {k:g}: {v:.6f}, best of the units {top:.6f}"
                )
                if hasattr(m, "theta"):
                    b = max(rows, key=lambda q: q[1])
                    print(
                        "   ",
                        [
                            getattr(m, a)
                            for a in ("dist_params", "beta", "theta")
                        ],
                        "best",
                        b[0],
                        [
                            getattr(b[3], a)
                            for a in ("dist_params", "beta", "theta")
                        ],
                    )
                else:
                    print(
                        "   ",
                        m.params,
                        "in unit 1:",
                        rows[0][3].params,
                        getattr(m, "lfp_p", ""),
                        getattr(m, "p", ""),
                    )

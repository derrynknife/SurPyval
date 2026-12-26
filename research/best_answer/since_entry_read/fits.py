"""Fits of data with units that entered late: python fits.py SEED SETS OUT
(run in each tree, then compare)."""

import pickle
import sys
import time
import warnings

import numpy as np

import surpyval as sp

np.seterr(all="ignore")
seed, sets = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
PLAIN = [
    "Gumbel",
    "Gompertz",
    "Weibull",
    "Logistic",
    "Normal",
    "Rayleigh",
    "ExpoWeibull",
    "GumbelLEV",
    "LogNormal",
]
REG = [
    "GumbelPH",
    "GumbelAFT",
    "GumbelPO",
    "GumbelAH",
    "PH:Gompertz",
    "AFT:Gompertz",
    "PO:Gompertz",
    "AH:Gompertz",
    "WeibullPH",
    "WeibullAFT",
    "WeibullPO",
    "WeibullAH",
    "GumbelDistributional",
    "WeibullDistributional",
    "Distributional:Gompertz",
    "WeibullMixtureCure",
    "WeibullPromotionTimeCure",
    "NormalPH",
    "LogisticPH",
]


def make():
    n = int(rng.integers(5, 30))
    tight = rng.choice([2.0, 5.0, 15.0])
    x = 5 * rng.weibull(tight, n) + rng.choice([0, 0, 10.0])
    c = rng.choice([0, 0, 0, 1], n)
    c[:3] = 0
    tl = np.where(rng.random(n) < 0.3, x * rng.uniform(0.2, 0.95, n), -np.inf)
    tr = np.full(n, np.inf)
    k = int(rng.integers(0, 4))
    top = x.copy()
    for _ in range(k):
        e = x.max() * rng.choice([1.1, 1.5, 2.0, 4.0, 10.0])
        kind = rng.integers(0, 5)
        d = x.std() * rng.choice([0.01, 0.3, 2.0])
        x = np.append(x, e + d)
        top = np.append(top, e + d + (d if kind == 3 else 0))
        c = np.append(c, [-1, -1, 0, 2, 1][kind])
        tl = np.append(tl, e)
        tr = np.append(tr, e + 4 * d if kind == 4 else np.inf)
    Z = rng.normal(size=(len(x), 1)).round(2)
    return (
        np.column_stack([x, top]),
        c,
        rng.choice([1, 1, 3], len(x)),
        np.column_stack([tl, tr]),
        Z,
        k,
    )


def main():
    out = {}
    for i in range(sets):
        x, c, n, t, Z, k = make()
        for name in PLAIN[i % 3 :: 3] + REG[i % 6 :: 6]:
            jobs = [("", {})]
            if name in ("Weibull", "Gompertz") and i % 4 == 0:
                jobs += [
                    ("offset", {"offset": True}),
                    ("zi", {"zi": True}),
                    ("lfp", {"lfp": True}),
                ]
            if name == "Gumbel" and i % 4 == 0:
                jobs += [("lfp", {"lfp": True})]
            for tag, kw in jobs:
                a, _, b = name.partition(":")
                f = getattr(sp, a)(getattr(sp, b)) if b else getattr(sp, a)
                args = {} if name in PLAIN else {"Z": Z}
                start = time.perf_counter()
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always")
                    try:
                        m = f.fit(x, c=c, n=n, t=t, **args, **kw)
                        r = [
                            np.asarray(m.params, float),
                            float(m.neg_ll()),
                            getattr(m, "maximum", None),
                            (
                                getattr(m, "gamma", 0),
                                getattr(m, "f0", 0),
                                getattr(m, "p", 1),
                            ),
                        ]
                    except Exception as e:  # noqa: BLE001
                        r = [
                            None,
                            None,
                            f"{type(e).__name__}: {str(e)[:160]}",
                            None,
                        ]
                ws = [
                    str(q.message)[:120]
                    for q in w
                    if "autograd" not in str(q.message)
                ]
                out[i, name, tag] = (r, ws, time.perf_counter() - start, k)
    pickle.dump(out, open(sys.argv[3], "wb"))
    print(len(out))


if __name__ == "__main__":
    main()

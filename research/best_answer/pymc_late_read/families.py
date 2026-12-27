"""log_likelihood's value and slopes against reference.py: python families.py OUT NAME,NAME"""

import pickle
import sys
import time
import warnings

import numpy as np

warnings.simplefilter("ignore")
import pytensor
import pytensor.tensor as pt
import reference as R

import surpyval as sp
from surpyval.pymc import log_likelihood

INF = np.inf
rng = np.random.default_rng(404)


def U(a, b):
    return rng.uniform(a, b)


def E(a, b):
    return float(np.exp(U(np.log(a), np.log(b))))


POINT = {
    "Weibull": lambda: (U(3, 7), E(0.6, 60)),
    "Exponential": lambda: (E(0.05, 3000),),
    "Rayleigh": lambda: (E(0.02, 8),),
    "Gompertz": lambda: (U(0.05, 3), E(1e-6, 0.1)),
    "Gumbel": lambda: (U(3, 7), E(0.05, 3)),
    "Normal": lambda: (U(3, 7), E(0.01, 3)),
    "LogNormal": lambda: (U(1, 2), E(0.002, 1)),
    "Logistic": lambda: (U(3, 7), E(0.0005, 2)),
    "LogLogistic": lambda: (U(3, 7), E(0.7, 9000)),
    "Gamma": lambda: (E(0.5, 30), E(0.1, 6)),
    "GeneralizedGamma": lambda: (
        U(1, 2),
        E(0.03, 1),
        rng.choice([-1, 1]) * U(0.15, 1.5),
    ),
    "InverseGaussian": lambda: (U(3, 7), E(1, 4000)),
    "BirnbaumSaunders": lambda: (E(0.004, 1), U(3, 7)),
}
ORD = [
    (3.0, 3.0, 0, 1, -INF, INF),
    (5.0, 5.0, 1, 2, -INF, INF),
    (4.0, 4.0, 0, 2, 1.0, INF),
    (2.0, 4.5, 2, 1, -INF, INF),
    (3.5, 3.5, -1, 1, -INF, 9.0),
    (3.5, 3.5, 1, 1, 2.0, 8.0),
]
LATE = {
    "left": (24.5, 24.5, -1, 3, 24.0, INF),
    "window, left": (24.5, 24.5, -1, 1, 24.0, 26.0),
}
SAYS = {
    "exact": (24.001, 24.001, 0, 1, 24.0, INF),
    "right": (24.001, 24.001, 1, 2, 24.0, INF),
    "between": (24.001, 24.01, 2, 1, 24.0, INF),
    "window, exact": (24.001, 24.001, 0, 1, 24.0, 24.02),
    "window, right": (24.001, 24.001, 1, 1, 24.0, 24.02),
    "window, between": (24.001, 24.01, 2, 1, 24.0, 24.02),
}


def turned(name, r):
    lo, hi, c, n, tl, tr = r
    f = (
        (lambda v: 10 - v)
        if name in R.REAL
        else (lambda v: 10 / v if v != INF else 0.0)
    )
    return (
        f(hi),
        f(lo),
        -c if c < 2 else c,
        n,
        f(tr) if tr != INF else -INF,
        f(tl),
    )


def dataset(rows):
    lo, hi, c, n, tl, tr = zip(*rows)
    return dict(
        x=[[a, b] if k == 2 else a for a, b, k in zip(lo, hi, c)],
        c=list(c),
        n=list(n),
        tl=list(tl),
        tr=list(tr),
    )


def main():
    out = {}
    global rng
    for j, (name, draw) in enumerate(POINT.items()):
        rng = np.random.default_rng(404 + j)
        if name not in sys.argv[2].split(","):
            continue
        dist = getattr(sp, name)
        names = list(dist.parameter_names)
        v = [pt.dscalar(q) for q in names]
        pts = [draw() for _ in range(40)]
        sets = {
            "ordinary": ORD,
            "sure late": ORD + list(LATE.values()),
            "late": ORD + list(SAYS.values()),
            "sure early": ORD + [turned(name, r) for r in LATE.values()],
            "early": ORD + [turned(name, r) for r in SAYS.values()],
        }
        for kind, rows in sets.items():
            s = time.time()
            term = log_likelihood(dist, **dataset(rows), **dict(zip(names, v)))
            f = pytensor.function(v, [term, *pytensor.grad(term, v)])
            s = time.time() - s
            for p in pts:
                want = R.with_slopes(lambda q: R.log_lik(name, rows, q), p)
                got = [float(g) for g in f(*[float(q) for q in p])]
                out[name, kind, p] = (want, got)
            print(name, kind, "compile", round(s, 1), flush=True)
    pickle.dump(out, open(sys.argv[1], "wb"))


if __name__ == "__main__":
    main()

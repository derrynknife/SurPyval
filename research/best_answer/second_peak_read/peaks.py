"""Truncated regressions: is a higher peak that a fit names a real one?
python peaks.py SEED SETS OUT (run in each tree)"""

import pickle
import sys
import warnings

import numpy as np

import surpyval as sp
import surpyval.univariate.regression._second_peak as SP

seed, sets = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
found = []
plain = SP.higher_peak


def kept(fun, x, hess, coefs, logs):
    got = plain(fun, x, hess, coefs, logs)
    with np.errstate(all="ignore"):
        found.append(
            None
            if got is None
            else (
                float(got[1]),
                float(fun(np.asarray(x, float)) - fun(got[0])),
            )
        )
    return got


import surpyval.univariate.regression as reg  # noqa: E402

for mod in list(sys.modules.values()):
    if getattr(mod, "higher_peak", None) is plain and mod is not SP:
        mod.higher_peak = kept
SP.higher_peak = kept
ZERO = [
    "WeibullPH",
    "WeibullPO",
    "WeibullAFT",
    "ExponentialPH",
    "PH:Gompertz",
    "PH:Gamma",
    "WeibullAH",
    "AFT:LogNormal",
    "AFT:LogLogistic",
    "GammaPO",
]
REAL = ["PH:Normal", "GumbelPH", "PH:Logistic", "AFT:Normal", "PO:Gumbel"]
out = {}
for i in range(sets):
    n = int(rng.integers(5, 14))
    z = rng.integers(0, 3, n) * 1.0 if i % 3 else rng.normal(size=n).round(1)
    x = (
        np.round(
            8
            * rng.weibull(rng.choice([0.6, 1.0, 2.5]), n)
            * np.exp(rng.choice([0, 0.4]) * z),
            1,
        )
        + 0.1
    )
    kind = i % 5
    real = i % 4 == 3
    if real:
        x = np.round(x - rng.choice([0, 6.0]), 1)
        if (x == 0).any():
            x = x + 0.05
    c = rng.choice([0, 0, 0, 1], n)
    c[:2] = 0
    lo = 0.0 if not real else rng.choice([0.0, -10.0, -np.inf])
    tl = np.where(
        rng.random(n) < 0.5,
        np.minimum(lo, x - 0.1) if real else 0.0,
        x - rng.uniform(0.05, 0.9, n) * (np.abs(x) if not real else 3),
    )
    if kind == 1:
        tl = np.full(n, -np.inf if real else 0.0)
    if kind == 2:
        tl = np.where(tl == 0, -np.inf, tl)
    tr = np.where(
        rng.random(n) < (0.5 if kind != 3 else 0.0),
        x + rng.exponential(6, n) + 0.1,
        np.inf,
    )
    X = np.column_stack([x, x])
    if kind == 4:
        c[2] = 2
        X[2] = [0.0 if not real else x[2], x[2] + 0.5]
        tl[2] = -np.inf if real else 0.0
        tr[2] = np.inf
    names = REAL if real else [ZERO[(i + j) % 10] for j in (0, 3, 7)]
    for name in names:
        a, _, b = name.partition(":")
        try:
            f = getattr(sp, a)(getattr(sp, b)) if b else getattr(sp, a)
        except Exception:  # noqa: BLE001
            continue
        found.clear()
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                m = f.fit(X, Z=z[:, None], c=c, tl=tl, tr=tr)
                r = (np.asarray(m.params, float), float(m.neg_ll()), m.maximum)
            except Exception as e:  # noqa: BLE001
                r = (None, None, f"{type(e).__name__}: {str(e)[:80]}")
        says = [str(q.message)[:300] for q in w if "igher" in str(q.message)]
        numpy_ = sum(issubclass(q.category, RuntimeWarning) for q in w)
        out[i, name] = (
            r,
            list(found),
            says,
            numpy_,
            sorted({str(q.message)[:50] for q in w}),
        )
pickle.dump(out, open(sys.argv[3], "wb"))

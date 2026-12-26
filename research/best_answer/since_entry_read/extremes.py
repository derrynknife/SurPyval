"""The likelihood and its slope at points a search may visit, on data with
units that entered late: python extremes.py SEED OUT (run in each tree, then
compare the two files)."""

import pickle
import sys
import warnings

import numpy as np
from autograd import grad

import surpyval as sp
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter

warnings.simplefilter("ignore")
np.seterr(all="ignore")
rng = np.random.default_rng(int(sys.argv[1]))
P = lambda k: np.exp(rng.normal(0, 2.0, k))  # noqa: E731
out = {}


def rows(late):
    x = [3.0, 5.0, 4.0, 2.0, 3.5]
    c, tl, tr = (
        [0, 1, 0, 2, 1],
        [-np.inf, -np.inf, 1, -np.inf, 2.0],
        [np.inf] * 4 + [9.0],
    )
    hi = [3.0, 5.0, 4.0, 4.5, 3.5]
    for kind in late:
        e = rng.choice([8.0, 12.0, 30.0])
        x0, h, cc, r = {
            "left": (e + 2, e + 2, -1, np.inf),
            "exact": (e + 0.1, e + 0.1, 0, np.inf),
            "right": (e + 0.1, e + 0.1, 1, np.inf),
            "between": (e + 0.1, e + 1, 2, np.inf),
            "window": (e + 0.1, e + 0.1, 1, e + 3),
            "leftw": (e + 1, e + 1, -1, e + 9),
        }[kind]
        x.append(x0)
        hi.append(h)
        c.append(cc)
        tl.append(e)
        tr.append(r)
    n = rng.integers(1, 4, len(x))
    d = sp.SurpyvalData(
        np.column_stack([x, hi]), c, n, t=np.column_stack([tl, tr])
    )
    d.add_covariates(np.linspace(-1, 1, len(x))[:, None])
    return d


SETS = [
    ["left"],
    ["exact"],
    ["right"],
    ["between"],
    ["window"],
    ["leftw"],
    ["left", "exact", "right", "between", "window", "leftw"],
]
dists = {
    n: d
    for n, d in vars(sp).items()
    if isinstance(d, ParametricFitter)
    and not getattr(d, "discrete", False)
    and n not in ("Beta", "Uniform", "Beta4")
}


def record(key, fun, at):
    r = []
    for f in (fun, grad(fun)):
        try:
            r.append(np.asarray(f(at), float))
        except Exception as e:  # noqa: BLE001
            r.append(f"{type(e).__name__}: {str(e)[:120]}")
    out[key] = (at, r)


for name, d in dists.items():
    k = len(d.bounds)
    for i in range(60):
        data = rows(SETS[i % 7])
        p = P(k)
        g, f0, pr, hr = [
            (0, 0, 1, 1),
            (0, 0, 1, 1),
            (-0.5, 0, 1, 1),
            (0, 0.1, 1, 1),
            (0, 0, 0.9, 1),
            (0, 0, 1, 1.7),
            (0, 0, 1 - 1e-12, 1),
        ][i % 5 if i < 40 else i % 7]
        record(
            (name, i, tuple(SETS[i % 7]), (g, f0, pr, hr)),
            lambda v: d._neg_ll_func(data, *v, g, f0, pr, hr=hr),
            p,
        )
presets = [
    n
    for n in dir(sp)
    if n.startswith(
        ("Weibull", "Gumbel", "LogNormal", "Exponential", "Logistic", "Gamma")
    )
    and hasattr(getattr(sp, n), "neg_ll")
]
gens = {
    f"{k}({d})": (k, d)
    for k in (
        "PH",
        "AFT",
        "PO",
        "AH",
        "PromotionTime",
        "PromotionTimeCure",
        "MixtureCure",
        "Distributional",
    )
    for d in ("Gompertz", "GumbelLEV", "ExpoWeibull", "Rayleigh")
}
mods = {n: getattr(sp, n) for n in presets}
for n, (k, d) in gens.items():
    try:
        mods[n] = getattr(sp, k)(getattr(sp, d))
    except Exception:  # noqa: BLE001
        pass
got = []
for name, m in mods.items():
    if not hasattr(m, "neg_ll"):
        continue
    got.append(name)
    for i in range(35):
        data = rows(SETS[i % 7])
        kd = (
            len(getattr(m.dist, "bounds", [0, 0])) if hasattr(m, "dist") else 2
        )
        at = None
        for extra in (1, 2, 3, 0, 4):
            p = np.r_[P(kd), rng.normal(0, 0.4, extra)]
            try:
                m.neg_ll(data, *p)
                at = p
                break
            except (TypeError, ValueError, IndexError):
                continue
        if at is None:
            out[name, i] = (None, ["no call"])
            continue
        record((name, i, tuple(SETS[i % 7])), lambda v: m.neg_ll(data, *v), at)
print(len(out), got)
pickle.dump(out, open(sys.argv[2], "wb"))

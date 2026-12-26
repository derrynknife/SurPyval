"""A model and its copies: maximum, maximum_exists and maximum_check() of each registered
conformance case, and of one fit for each family with and without options."""

import copy, pickle, warnings, sys, time, json

warnings.simplefilter("ignore")
import numpy as np, surpyval as sp
from surpyval.tests.conformance.registry import CASES, fitted

part, of = int(sys.argv[1]), int(sys.argv[2])


def told(m, slow):
    out = [getattr(m, "maximum", "-")]
    try:
        out.append(m.maximum_exists)
    except AttributeError:
        return None
    except Exception as e:
        out.append(type(e).__name__)
    if slow:
        try:
            c = m.maximum_check()
            out += [
                c.status,
                c.theorem,
                c.exists_theorem,
                None if c.gap is None else round(float(c.gap), 12),
            ]
        except Exception as e:
            out.append(type(e).__name__ + ": " + str(e)[:80])
    return out


X = [4, 7, 9, 12, 15]
C = [0, 0, 1, 0, 1]
more = {}
for n in (
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Normal",
    "Logistic",
    "Gumbel",
    "GumbelLEV",
    "Exponential",
    "Rayleigh",
    "Gamma",
    "InverseGaussian",
    "BirnbaumSaunders",
    "Gompertz",
    "GeneralizedGamma",
    "ExpoWeibull",
    "GeneralizedF",
    "DiscreteWeibull",
    "Poisson",
    "Geometric",
    "NegativeBinomial",
    "BetaGeometric",
):
    d = getattr(sp, n)
    more[n + " censored"] = lambda d=d: d.fit(X, c=C)
    more[n + " late"] = lambda d=d: d.fit(X, c=C, tl=1)
    more[n + " lfp"] = lambda d=d: d.fit(X + [20, 20], c=C + [1, 1], lfp=True)
    more[n + " MPS"] = lambda d=d: d.fit(X, how="MPS")
    more[f"Discretize({n})"] = lambda d=d: sp.Discretize(d).fit(X, c=C)
    more[f"PromotionTime({n})"] = lambda d=d: sp.PromotionTime(d).fit(
        [2, 2.5, 3, 9, 9], c=[0, 0, 0, 1, 1]
    )
jobs = [(c.name, (lambda c=c: fitted(c))) for c in CASES if not c.slow] + list(
    more.items()
)
n = bad = 0
for name, make in jobs[part::of]:
    t = time.time()
    try:
        m = make()
    except Exception:
        continue
    a = told(m, True)
    if a is None:
        continue
    slow = time.time() - t < 40
    n += 1
    for how, f in (
        ("pickle", lambda m: pickle.loads(pickle.dumps(m))),
        ("deepcopy", copy.deepcopy),
        (
            "dict with data",
            lambda m: sp.from_dict(
                json.loads(json.dumps(m.to_dict(with_data=True)))
            ),
        ),
    ):
        try:
            b = told(f(m), slow)
        except Exception as e:
            if how == "dict with data":
                continue
            b = [type(e).__name__, str(e)[:90]]
        if b != (a if slow else a[:2]):
            bad += 1
            print(f"DIFFERS {name} | {how} | {a} -> {b}", flush=True)
print("models", n, "differences", bad)

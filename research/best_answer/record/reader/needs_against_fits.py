"""The conditions of the page, written out afresh, against what a fit does."""

import sys

sys.path.insert(0, ".")
import warnings, collections, numpy as np, surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError

warnings.simplefilter("ignore")
np.seterr(all="ignore")


def tell(f, d, **o):
    try:
        m = f.fit(**d, **o)
    except NoFiniteMaximumError:
        return "refused"
    except ValueError as e:
        return "other: " + str(e)[:60]
    return m.maximum + "/" + str(m.maximum_exists)


for f, d in (
    (sp.DiscreteWeibull, dict(x=[4, 5])),
    (sp.DiscreteWeibull, dict(x=[4, 6])),
    (sp.Poisson, dict(x=[0, 3], c=[0, 1])),
    (sp.Geometric, dict(x=[1, 3], c=[0, 1])),
    (sp.Poisson, dict(x=[0, 0])),
    (sp.Poisson, dict(x=[2, 3], c=[-1, 1])),
):
    print(f.name, d, tell(f, d))


def ranges(x, c):
    return np.where(c == -1, -np.inf, x), np.where(c == 1, np.inf, x)


def meets(a, b):
    return a.max() <= b.min()


k = collections.defaultdict(list)
for s in range(260):
    r = np.random.default_rng([19, s])
    n = int(r.integers(1, 5))
    x = r.integers(1, 7, n).astype(float)
    c = r.choice([0, 1, -1], n, p=[0.4, 0.35, 0.25])
    a, b = ranges(x, c)

    def cond(scale):
        ok = not meets(a, b)
        if ok and not (c == 0).any():
            ok = scale(x[c == -1]).mean() > scale(x[c == 1]).mean() + 1e-12
        return ok

    for f, sc in (
        (sp.Weibull, np.log),
        (sp.Normal, lambda v: v),
        (sp.LogLogistic, np.log),
        (sp.Gamma, np.log),
    ):
        k[f.name].append(
            (cond(sc), tell(f, dict(x=x, c=c)), x.tolist(), c.tolist())
        )
    k["Exponential"].append(
        (
            (c != 1).any() and (c != -1).any(),
            tell(sp.Exponential, dict(x=x, c=c)),
            x.tolist(),
            c.tolist(),
        )
    )
    if (c == 0).any():
        q = c != 1
        k["Weibull lfp"].append(
            (
                not meets(a[q], b[q]),
                tell(sp.Weibull, dict(x=x, c=c), lfp=True),
                x.tolist(),
                c.tolist(),
            )
        )
        z = dict(x=np.r_[0, x], c=np.r_[0, c])
        if not (c == -1).any():
            k["Weibull zi"].append(
                (
                    not meets(a, b),
                    tell(sp.Weibull, z, zi=True),
                    x.tolist(),
                    c.tolist(),
                )
            )
for f, v in k.items():
    t = collections.Counter((bool(a), b) for a, b, *_ in v)
    print(f, dict(t))
    for a, b, x, c in v:
        if a != b.endswith("/True"):
            print("   differs:", a, b, x, c)
            break

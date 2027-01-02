"""Fits with a weighted exposure, for one tree against another: a digest of the bits
of the parameters, the likelihood and the covariance."""

import sys, warnings, hashlib, time, numpy as np, surpyval as sp
from surpyval.tests.conformance.registry_cases import joint_data
from surpyval.tests.conformance.registry_fixtures import joint_causes_data

warnings.simplefilter("ignore")


def D():
    return {
        k: (v[:16].copy() if hasattr(v, "copy") else v[:16])
        for k, v in joint_data().items()
    }


def h(a):
    return np.asarray(a, float).tobytes().hex()


cases = {}


def cov(m):
    try:
        return m.covariance()
    except ValueError:
        return [0.0]


d = D()
cases["right censored"] = d
x = np.asarray(d["x"], float)
c = np.asarray(d["c"]).copy()
f = np.flatnonzero(c == 0)


def cut(markers, upto):
    return [
        {t: y for t, y in m.items() if t <= u} for m, u in zip(markers, upto)
    ]


q = D()
xi = []
cc = c.copy()
up = x.copy()
for j, i in enumerate(range(x.size)):
    if i in f[:8]:
        xi.append([x[i] - 60 if x[i] > 60 else x[i] * 0.7, x[i] + 30])
        cc[i] = 2
        up[i] = xi[-1][0]
    else:
        xi.append(x[i])
q["x"], q["c"], q["markers"] = (
    np.array([v if isinstance(v, list) else [v, v] for v in xi]),
    cc,
    cut(q["markers"], up),
)
cases["interval censored"] = q
q = D()
cc = c.copy()
cc[f[:3]] = -1
q["c"] = cc
q["markers"] = [
    ({0.0: list(m.values())[0]} if i in f[:3] and False else m)
    for i, m in enumerate(q["markers"])
]
cases["left censored"] = q
q = D()
q["tl"] = np.minimum(0.3 * x, 100.0)
cases["late entry"] = q
q = D()
q["t"] = np.c_[np.minimum(0.3 * x, 100.0), np.full(x.size, np.inf)]
cases["t given"] = q
q = D()
q["t"] = np.c_[np.zeros(x.size), np.where(c == 0, 2000.0, np.inf)]
cases["t given, right truncated"] = q
cases["two causes"] = joint_causes_data()
trunc = cases.pop("t given, right truncated")
del cases["t given"]
for w in (("exponential", 180.0), ("window", 200.0)):
    for F in (sp.JointPH, sp.JointAFT):
        for nm, q in cases.items():
            q = dict(q)
            xx = q.pop("x")
            t = time.time()
            try:
                m = F(sp.Weibull, link="cumulative", weight=w).fit(xx, **q)
                print(
                    w[0],
                    F.__name__,
                    nm,
                    "|",
                    hashlib.md5(
                        (h(m.params) + h(m.neg_ll()) + h(cov(m))).encode()
                    ).hexdigest(),
                    m.neg_ll(),
                    "|",
                    round(time.time() - t, 1),
                    flush=True,
                )
            except Exception as e:
                print(
                    w[0],
                    F.__name__,
                    nm,
                    "|",
                    type(e).__name__,
                    str(e)[:140].replace("\n", " "),
                    "| 0",
                    flush=True,
                )

# right truncation: the likelihood and its slopes at fixed places
from surpyval.univariate.joint import _newton as N
from surpyval.univariate.joint.joint_model import internal_theta
import autograd
from surpyval.univariate.joint import _likelihood as lk

for w in (("exponential", 180.0), ("window", 200.0)):
    q = dict(cases["right censored"])
    m = sp.JointPH(sp.Weibull, link="cumulative", weight=w).fit(
        q.pop("x"), **q
    )
    layout = None
    q = dict(trunc)
    xx = q.pop("x")
    from surpyval.univariate.joint import _bounds

    m.params = np.asarray(m.params, float)
    got = []

    class Stop(Exception):
        pass

    real = lk.settled_nodes

    def spy(*a, **k):
        out = real(*a, **k)
        got.append(out[2].value)
        if len(got) >= 12:
            raise Stop
        return out

    lk.settled_nodes = spy
    for mod in list(__import__("sys").modules.values()):
        if getattr(mod, "settled_nodes", None) is real:
            mod.settled_nodes = spy
    t = time.time()
    try:
        sp.JointPH(sp.Weibull, link="cumulative", weight=w).fit(xx, **q)
    except Stop:
        pass
    print(
        w[0],
        "right truncated, first likelihoods",
        len(got),
        hashlib.md5(np.array(got, float).tobytes()).hexdigest(),
        got[-1],
        "|",
        round(time.time() - t, 1),
        flush=True,
    )
    for mod in list(__import__("sys").modules.values()):
        if getattr(mod, "settled_nodes", None) is spy:
            mod.settled_nodes = real

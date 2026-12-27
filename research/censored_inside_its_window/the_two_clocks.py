import sys

sys.argv = ["x", "none", "190"]
from own import *
from scipy.stats import weibull_min as W
from surpyval.ml import SurvivalTree
from surpyval.univariate.equivalence import SecondaryClock as SC

a, b, Z, e = data("L")
for kd in ("weibull", "non-parametric"):
    r = [
        np.ravel(
            SurvivalTree.fit(
                Z=np.column_stack([Z, np.arange(36) % 7]),
                kind=kd,
                random_state=1,
                **q,
            ).sf(grid, np.array([[0.0, 1.0]]))
        )
        for q in (a, b)
    ]
    print("tree seeded", kd, np.abs(r[0] - r[1]).max())


def ll(lo, hi, c, tl, al, be, full):
    S = lambda v: np.exp(
        -((np.maximum(np.where(np.isfinite(v), v, 0), 0) / al) ** be)
    )
    f = lambda v: be / al * (v / al) ** (be - 1) * S(v)
    t = 0
    for l, h, cc, u in zip(lo, hi, c, tl):
        s = S(u)
        t += (
            np.log(f(h) / s)
            if cc == 0
            else (
                np.log((S(l) - S(h)) / s)
                if cc == 2
                else np.log(((1 - S(h)) if full else (s - S(h))) / s)
            )
        )
    return -t


# no service ever: the plain Weibull, whose likelihood is known
for lab, serv in [("serviced at 1", [[1.0] for _ in Z])]:
    for q, w in ((a, "c=-1, tl"), (b, "c=2")):
        t0 = np.where(np.isfinite(q["tl"]), q["tl"], 0.0)
        m = sp.WeibullServiceAgeing.fit(services=serv, **dict(q, tl=t0))
        v = m.neg_ll
        v = float(v() if callable(v) else v)
        print("service", lab, w, v, np.round(np.ravel(m.params), 4), m.maximum)
        if not serv[0]:
            p = np.ravel(m.params)
            x = np.atleast_2d(q["x"].T).T
            lo, hi = (x[:, 0], x[:, -1])
            print(
                "   by hand at these: inside the window",
                ll(lo, hi, q["c"], t0, p[0], p[1], False),
                "outside",
                ll(lo, hi, q["c"], t0, p[0], p[1], True),
            )
for q, w in ((a, "c=-1, tl"), (b, "c=2")):
    t0 = np.where(np.isfinite(q["tl"]), q["tl"], 0.0)
    s = np.linspace(0.5, 1.5, 36)
    x = q["x"]
    x2 = x * (s if x.ndim == 1 else s[:, None])
    try:
        m = sp.WeibullEquivalence.fit(x2=SC(x2, tl=t0 * s), **dict(q, tl=t0))
        v = m.neg_ll
        print(
            "equivalence",
            w,
            float(v() if callable(v) else v),
            np.round(np.ravel(m.params), 4),
            m.maximum,
        )
    except Exception as ex:
        print(w, ex)
print(sp.Weibull.fit(**a).neg_ll(), sp.Weibull.fit(**b).neg_ll())

# one small set that shows it
x = [5, 8, 9, 11, 14, 6, 7, 12.0]
c = [-1, -1, -1, 0, 0, 0, 0, 1]
tl = [4, 7, 8, 0, 3, 0, 2, 5.0]
lo = [4, 7, 8, 11, 14, 6, 7, 12.0]
ci = [2, 2, 2, 0, 0, 0, 0, 1]
# one item: failed before 8.7 (or in (8.5, 8.7]), entered at 8.5; every other item exact
xs = [5, 8, 9, 11, 14, 6, 7, 12.0, 10, 4]
svc = [[3], [3, 6], [5], [2], [6], [], [4], [3, 9], [7], [1]]
for lab, xx, cc in (
    ("c=-1", xs + [8.7], [0] * 10 + [-1]),
    ("c=2", [[v, v] for v in xs] + [[8.5, 8.7]], [0] * 10 + [2]),
    ("left out", xs, [0] * 10),
):
    tt = [0.0] * 10 + [8.5]
    k = len(cc)
    try:
        m = sp.WeibullServiceAgeing.fit(
            xx, c=cc, tl=tt[:k], services=(svc + [[2]])[:k]
        )
        v = m.neg_ll
        print(
            "service small",
            lab,
            round(float(v() if callable(v) else v), 4),
            np.round(np.ravel(m.params), 3),
        )
    except ValueError as ex:
        print("service small", lab, str(ex)[:120])
    s2 = np.array([2, 5, 3, 9, 6, 4, 2, 10.0, 3, 1] + [4.0])[:k]
    z2 = (
        s2
        if np.ndim(xx[0]) == 0
        else np.column_stack([np.r_[s2[:10], 3.9], s2])
    )
    try:
        m = sp.WeibullEquivalence.fit(
            xx, SC(z2, tl=np.r_[np.zeros(10), 3.9][:k]), c=cc, tl=tt[:k]
        )
        v = m.neg_ll
        print(
            "equivalence small",
            lab,
            round(float(v() if callable(v) else v), 4),
            np.round(np.ravel(m.params), 3),
        )
    except ValueError as ex:
        print("equivalence small", lab, str(ex)[:120])

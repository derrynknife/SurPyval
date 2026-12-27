import sys

sys.argv = ["x", "none", "190"]
from own import *
import surpyval.recurrent as rc, inspect
from surpyval.univariate.equivalence import SecondaryClock as SC
from surpyval.multivariate import BivariateTurnbull


def show(name, f, kinds="LRS", d=data):
    for kind in kinds:
        a, b, Z, e = d(kind)
        o = []
        for q in (a, b):
            try:
                o.append(f(q, Z, e))
            except Exception as ex:
                o.append(short(ex))
        if any(isinstance(v, str) for v in o):
            print(
                name,
                kind,
                "refused by both: " + o[0] if o[0] == o[1] else f"UNLIKE {o}",
                flush=True,
            )
            continue
        far = float(np.nanmax(np.abs(np.asarray(o[0]) - np.asarray(o[1]))))
        print(
            name,
            kind,
            "holds" if far < 1e-4 else "DIFFERS",
            f"{far:.2g}",
            flush=True,
        )


from surpyval.ml import RandomSurvivalForest, SurvivalTree


def forest(M, **k):
    return lambda q, Z, e: np.r_[
        tuple(
            np.ravel(
                (m if "m" in globals() and False else fitted(M, q, Z, k)).sf(
                    grid, np.array([w])
                )
            )
            for w in ([0.0, 1.0], [1.0, 5.0])
        )
    ]


def fitted(M, q, Z, k):
    return M.fit(Z=np.column_stack([Z, np.arange(len(Z)) % 7]), **k, **q)


for kd in ("weibull", "exponential", "non-parametric"):
    show("SurvivalTree " + kd, forest(SurvivalTree, kind=kd))
    show(
        "RandomSurvivalForest " + kd,
        forest(RandomSurvivalForest, kind=kd, n_trees=5, random_state=1),
    )


def age(q, Z, e):
    m = sp.WeibullServiceAgeing.fit(services=[[1.0] for _ in Z], **q)
    v = m.neg_ll
    return [float(v() if callable(v) else v)]


show("WeibullServiceAgeing", age)


def equ(q, Z, e):
    x = np.asarray(q["x"])
    return [
        float(
            sp.WeibullEquivalence.fit(
                x2=SC(
                    x
                    * np.linspace(0.5, 1.5, len(Z)).reshape(
                        (-1,) + (1,) * (x.ndim - 1)
                    ),
                    tl=(
                        np.where(
                            np.isfinite(q.get("tl", np.full(len(Z), -inf))),
                            q.get("tl", 0) * np.linspace(0.5, 1.5, len(Z)),
                            0.0,
                        )
                        if "tl" in q
                        else None
                    ),
                ),
                **(
                    dict(q, tl=np.where(np.isfinite(q["tl"]), q["tl"], 0.0))
                    if "tl" in q
                    else q
                ),
            ).neg_ll()
        )
    ]


show("WeibullEquivalence", equ)


def two(q, Z, e):
    x = np.asarray(q["x"])
    x = x if x.ndim == 2 else np.column_stack([x, x])
    lo, hi = x[:, 0], x[:, 1]
    tl = q.get("tl", np.full(len(Z), -inf))
    tr = q.get("tr", np.full(len(Z), inf))
    c = np.column_stack([q["c"], np.zeros(len(Z), int)])
    other = np.linspace(2, 9, len(Z))
    xl = np.column_stack([np.where(q["c"] == -1, -inf, lo), other])
    xr = np.column_stack([np.where(q["c"] == 1, inf, hi), other])
    t = np.stack(
        [
            np.column_stack([tl, tr]),
            np.column_stack([np.full(len(Z), -inf), np.full(len(Z), inf)]),
        ],
        1,
    )
    m = BivariateTurnbull.fit(c=c, xl=xl, xr=xr, t=t)
    return np.ravel([m.sf([[g, 3.0]]) for g in grid])


show("BivariateTurnbull", two)
show(
    "gray_test",
    lambda q, Z, e: [
        float(
            np.ravel(
                sp.gray_test(
                    e=np.where(q["c"] == 1, None, e), group=Z[:, 0], **q
                ).statistic
            )[0]
        )
    ],
)


# recurrent events: a count known only by x, of an item that entered at tl
def rec(kind):
    r = np.random.default_rng(9)
    i = []
    x = []
    c = []
    n = []
    tl = []
    X = []
    C = []
    for k in range(8):
        ent = float(k % 4) * 2
        first = ent + 3 + k * 0.5
        cnt = int(r.integers(1, 4))
        ev = np.sort(first + r.uniform(0, 20, 5))
        end = 30.0
        for a, b, cc, nn in (
            [(ent, first, -1, cnt)]
            + [(v, v, 0, 1) for v in ev]
            + [(end, end, 1, 1)]
        ):
            i.append(k)
            x.append(b)
            c.append(cc)
            n.append(nn)
            tl.append(ent)
            X.append([a, b])
            C.append(2 if cc == -1 else cc)
    base = dict(i=np.array(i), n=np.array(n), tl=np.array(tl))
    return (
        dict(base, x=np.array(x), c=np.array(c)),
        dict(base, x=np.array(X), c=np.array(C)),
        np.array(i)[:, None] % 2 * 1.0,
        None,
    )


def rv(f):
    def g(q, Z, e):
        m = f(q, Z)
        v = getattr(m, "neg_ll", None)
        v = v() if callable(v) else v
        return (
            [v, *np.log(np.asarray(m.cif(np.array([5.0, 10, 20])), float))]
            if v is not None
            else np.ravel(m.mcf(np.array([5.0, 10, 20])))
        )

    return g


for nme in sorted(dir(rc)):
    F = getattr(rc, nme)
    if nme in ("ChangePoint", "EffortClock", "SplineNHPP"):
        try:
            F = F() if nme != "EffortClock" else F
        except Exception as ex:
            print(nme, short(ex))
            continue
    for f in ("fit", "fit_bayes"):
        g = getattr(F, f, None)
        if g is None or nme.endswith("_"):
            continue
        try:
            p = inspect.signature(g).parameters
        except Exception:
            continue
        if not {"c", "tl"} <= set(p):
            continue

        def go(q, Z, g=g, p=p):
            k = dict(q)
            if "Z" in p:
                k["Z"] = Z
            if "e" in p:
                k["e"] = np.where(q["c"] == 1, None, "a")
            return g(**k)

        show(nme + "." + f, rv(go), "L", rec)

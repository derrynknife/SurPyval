"""Truth of the refusals' sentences on random data of every kind, by linear programs."""

import sys, warnings, numpy as np, surpyval as sp
from collections import Counter
from scipy.optimize import linprog

warnings.simplefilter("ignore")
np.seterr(all="ignore")
C = Counter()
bad = []
inf = np.inf


def feas(A, b, nv, obj=None):
    r = linprog(
        np.zeros(nv) if obj is None else obj,
        A_ub=A,
        b_ub=b,
        bounds=[(None, None)] * nv if obj is None else [(-1, 1)] * nv,
    )
    return r


AL=sp.AcceleratedLife; M=sp.life_models
FITS=[("PH",sp.WeibullPH.fit),("AFT",sp.LogNormalAFT.fit),("POLL",sp.PO(sp.LogLogistic).fit),("LifeP",AL(sp.Weibull,M.Power).fit),("LifeE",AL(sp.LogNormal,M.Exponential).fit),("DistMu",lambda **k:sp.Distributional(sp.LogNormal).fit(**k,covariates={"mu":[0]})),("Frail",lambda **k:sp.WeibullFrailty.fit(**k,groups=np.arange(len(k["c"]))//2))]
if len(sys.argv)>3: FITS=[v for v in FITS if v[0] in sys.argv[3].split(",")]
R=open(sys.argv[4],"w") if len(sys.argv)>4 else None
for s in range(int(sys.argv[1]), int(sys.argv[2])):
    r = np.random.default_rng([s, 2408])
    n = int(r.integers(3, 8))
    z = r.choice([1.0, 2.0, 3.0], n)
    w = s % 4
    lo = np.round(np.exp(r.normal(1 + 0.4 * z, 0.35)), 1) + 0.1
    hi = np.round(lo * (1 + r.uniform(0.1, 1.2, n)), 1) + 0.1
    c = r.choice([-1, 0, 1, 2], n, p=[0.25, 0.15, 0.3, 0.3])
    k = {}
    lo2 = np.where(c == 0, hi, np.where(c == -1, 0, np.where(c == 1, hi, lo)))
    up = np.where(c == 1, inf, hi)
    tl = np.zeros(n)
    tr = np.full(n, inf)
    if w in (1, 3):
        tl = np.where(
            c == -1,
            np.where(r.random(n) < 0.6, np.round(hi * r.uniform(0, 0.9, n), 1), 0),
            np.where((r.random(n) < 0.6) & (c == 2), lo2, np.round(lo2 * r.uniform(0, 0.9, n), 1)),
        )
        k["tl"] = tl
    if w in (2, 3):
        tr = np.where(
            c == 1,
            np.where(r.random(n) < 0.3, np.round(hi * 1.4, 1), inf),
            np.where(
                (r.random(n) < 0.5) & (c != 0), hi, np.where(r.random(n) < 0.5, np.round(hi * 1.5, 1), inf)
            ),
        )
        k["tr"] = tr
    x = np.c_[np.where(c == 2, lo, hi), hi]
    for name, f in FITS:
        try:
            M_=f(x=x, c=c, Z=z[:, None], **k)
            R and R.write(repr((s,name,M_.maximum,[float(v) for v in M_.params]))+chr(10))
            C[w, "fitted"] += 1
            continue
        except Exception as e:
            m = str(e)
            R and R.write(repr((s,name,type(e).__name__))+chr(10))

        failed = np.isfinite(up)
        L = np.where(c == -1, np.maximum(tl, 0), lo2)
        U = np.minimum(up, tr)
        ex = c == 0
        Lp = np.where(L > 0, np.log(np.where(L > 0, L, 1)), -inf)
        Up = np.log(U)
        Lo = np.where(~ex & (L <= tl), -inf, Lp)
        Uo = np.where(~ex & (U >= tr), inf, Up)
        cl = "counting a range as open" in m
        a, b = (Lo, Uo) if cl else (Lp, Up)
        g = np.c_[np.ones(n), np.log(z) if name=='LifeP' else 1/z if name=='LifeE' else z]
        q, u = np.isfinite(a), np.isfinite(b)
        line = lambda G: feas(np.r_[G[u], -G[q]], np.r_[b[u], -a[q]] + 1e-9, G.shape[1]).status == 0
        if "separate the units found failed from those still running" in m or "one age, moving with" in m:
            kind = "law"
            ok = line(g)
        elif "can have been at one age" in m or "is at the age" in m or "can have been at the age" in m:
            kind = "one age"
            ok = line(g[:, :1])
        elif "grows without bound" in m and ("coefficient" in m or "life-model parameter" in m):
            kind = "cov"
            up_ = np.isfinite(Lo) & ~ex
            dn = np.isfinite(Uo) & ~ex  # may not get shorter / longer
            A = np.r_[-g[up_], g[dn], g[ex], -g[ex]]
            run = c == 1
            says = "separates the failures from the units still running" in m or "separates the failures from" in m
            ff = "every unit of a group was found failed" in m

            def can(sel, sg):
                return any(
                    -linprog(-sg * g[i], A_ub=A, b_ub=np.zeros(len(A)), bounds=[(-1, 1)] * 2).fun > 1e-7
                    for i in np.flatnonzero(sel)
                )

            ok = can(run & ~dn, 1) if says else (can((c == -1) & ~up_, -1) if ff else True)
            kind += " separates" if says else " found failed" if ff else " no reason"
        elif "reproduce every failure age exactly" in m:
            kind="exact"; ok=line(np.c_[np.ones(n),g[:,1]]); a,b=Lo,Uo; q,u=np.isfinite(a),np.isfinite(b); op=line(g); kind+=" plain true" if ok else " plain false"; ok=op
        elif "no unit failed" in m:
            kind = "none failed"
            ok = bool((c == 1).all())
        elif "no unit is known to have failed" in m:
            kind = "none known failed"
            ok = not np.isfinite(Uo).any()
        elif "every unit was found failed" in m:
            kind = "all found failed"
            ok = not np.isfinite(a).any()
        else:
            C[w, "other", m[18:75]] += 1
            continue
        C[
            kind,
            "windows" if w else "none",
            ("clause" if cl else ""),
            "running" if (c == 1).any() else "none running",
            name if name not in ('PH','AFT') else '',ok,
        ] += 1
        if not ok:
            bad.append(
                (
                    s,
                    name,
                    kind,
                    c.tolist(),
                    x.tolist(),
                    z.tolist(),
                    {i: j.tolist() for i, j in k.items()},
                    m[:260],
                )
            )
print(*sorted(map(str, C.items())), sep="\n")
print(len(bad))
print(*bad[:6], sep="\n")

"""Whether a censored life is read inside its own truncation window by every
fit: c=-1 with tl, or c=1 with tr, against the same lives as c=2 intervals."""

import sys, warnings, numpy as np, surpyval as sp

warnings.simplefilter("ignore")
inf = np.inf


def data(kind, s=0, N=36):
    alone = kind == "S"
    kind = "R" if alone else kind
    r = np.random.default_rng([2437, s])
    Z = r.integers(0, 2, (N, 1)).astype(float)
    y = 10 * r.weibull(1.8, N) * np.exp(-0.3 * Z[:, 0]) + 0.5
    y = np.round(y, 2)
    e = np.where(r.random(N) < 0.5, "a", "b").astype(object)
    a = dict(
        x=y.copy(), c=np.zeros(N, int), tl=np.full(N, -inf), tr=np.full(N, inf)
    )
    lo, hi = y.copy(), y.copy()
    cb = np.zeros(N, int)
    k = np.arange(10)
    if kind == "L":
        a["tl"][:20] = np.round(y[:20] * r.uniform(0.3, 0.8, 20), 2)
        up = np.round(y[k] * 1.4, 2)
        a["x"][k] = up
        a["c"][k] = -1
        lo[k] = a["tl"][k]
        hi[k] = up
        cb[k] = 2
    else:
        a["tr"][:20] = np.round(y[:20] * r.uniform(1.3, 2.0, 20), 2)
        dn = np.round(y[k] * 0.7, 2)
        a["x"][k] = dn
        a["c"][k] = 1
        lo[k] = dn
        hi[k] = a["tr"][k]
        cb[k] = 2
    b = dict(x=np.column_stack([lo, hi]), c=cb, tl=a["tl"], tr=a["tr"])
    if alone:
        for q in (a, b):
            q["tr"][10:] = inf
    drop = "tr" if kind == "L" else "tl"
    for q in (a, b):
        q.pop(drop)
    return a, b, Z, e


grid = np.array([2.0, 4, 6, 8, 10, 13])


def numbers(m):
    out = {}
    for f in ("neg_ll",):
        try:
            v = getattr(m, f)
            out[f] = float(v() if callable(v) else v)
        except Exception:
            pass
    if "neg_ll" not in out:
        for f in ("_neg_ll", "log_likelihood", "loglik"):
            v = getattr(m, f, None)
            if isinstance(v, (int, float)):
                out[f] = float(v)
                break
    for f in ("params", "beta", "betas", "coefficients"):
        v = getattr(m, f, None)
        try:
            if v is not None:
                out["params"] = np.ravel(np.asarray(v, float))
                break
        except Exception:
            pass
    for a in (
        (grid,),
        (grid, np.zeros((1, 1))),
        (grid, np.zeros(1)),
        (grid, "a"),
    ):
        for f in ("sf", "cif"):
            try:
                out[f] = np.ravel(np.asarray(getattr(m, f)(*a), float))
            except Exception:
                pass
        if "sf" in out or "cif" in out:
            break
    return out


def short(e):
    return f"{type(e).__name__}: {str(e)[:int(sys.argv[2]) if len(sys.argv)>2 else 230]}"


def compare(name, fit, extract=numbers, kinds="LRS", ties=False):
    for kind in kinds:
        a, b, Z, e = data(kind)
        res = []
        for q in (a, b):
            try:
                res.append(extract(fit(dict(q), Z, e)))
            except Exception as ex:
                res.append(short(ex))
        A, B = res
        if isinstance(A, str) or isinstance(B, str):
            print(
                f"{name} | {kind} | censored: {A if isinstance(A,str) else 'TAKES IT '+str({k:np.round(v,3).tolist() for k,v in A.items()})[:150]} | interval: {B if isinstance(B,str) else 'takes it'}",
                flush=True,
            )
            continue
        far = {
            k: (
                float(np.nanmax(np.abs(np.asarray(A[k]) - np.asarray(B[k]))))
                if np.shape(A[k]) == np.shape(B[k]) and np.size(A[k])
                else "shape"
            )
            for k in A
            if k in B
        }
        ok = bool(far) and all(
            v != "shape" and v < (1e-6 if k == "neg_ll" or "ll" in k else 2e-3)
            for k, v in far.items()
        )
        print(
            f"{name} | {kind} | {'holds' if ok else 'DIFFERS'} | "
            + ", ".join(
                f"{k} {v if v=='shape' else format(v,'.2g')}"
                for k, v in far.items()
            ),
            flush=True,
        )


P = lambda d: {n: sp.prior.around(v, between=b) for n, (v, b) in d.items()}
WB = P({"alpha": (9, (2, 30)), "beta": (1.8, (0.6, 5))})
CB = P(
    {
        "a: alpha": (12, (3, 50)),
        "a: beta": (1.8, (0.6, 5)),
        "b: alpha": (12, (3, 50)),
        "b: beta": (1.8, (0.6, 5)),
    }
)
G = {}


def add(g, name, fit, **k):
    G.setdefault(g, []).append((name, fit, k))


# non-parametric
for n in ("Turnbull", "KaplanMeier", "NelsonAalen", "FlemingHarrington"):
    add("np", n, lambda q, Z, e, n=n: getattr(sp, n).fit(**q))
for t in ("Nelson-Aalen", "Kaplan-Meier"):
    add(
        "np",
        "Turnbull " + t,
        lambda q, Z, e, t=t: sp.Turnbull.fit(turnbull_estimator=t, **q),
    )


def flat(v):
    try:
        return {"value": np.ravel(np.asarray(v, float))}
    except Exception:
        pass
    out = {}
    for k in ("statistic", "p_value", "p", "stat"):
        w = v.get(k) if isinstance(v, dict) else getattr(v, k, None)
        if isinstance(w, (int, float, np.floating)):
            out[k] = float(w)
    return out


def group(q, Z):
    return dict(q, Z=np.where(Z[:, 0] > 0, "u", "v"))


for n in (
    "interval_logrank",
    "logrank",
    "maxcombo_logrank",
    "permutation_logrank",
    "pairwise_logrank",
    "trend_logrank",
    "life_table",
    "person_years",
    "pseudo_survival",
    "pseudo_rmst",
):

    def f(q, Z, e, n=n):
        import inspect

        g = getattr(sp, n)
        p = inspect.signature(g).parameters
        k = dict(q)
        for a in ("groups", "group", "Z"):
            if a in p:
                k[a] = np.where(Z[:, 0] > 0, 1, 0)
        if "at" in p:
            k["at"] = 5.0
        if "t" in p and n.startswith("pseudo"):
            k["t"] = 5.0
        if "tau" in p:
            k["tau"] = 8.0
        if "breaks" in p:
            k["breaks"] = [0, 4, 8, 40]
        return g(**k)

    add("np", n, f, extract=flat)
# semi-parametric
add("cox", "CoxPH", lambda q, Z, e: sp.CoxPH.fit(Z=Z, **q))
add("cox", "IntervalCoxPH", lambda q, Z, e: sp.IntervalCoxPH.fit(Z=Z, **q))
add(
    "cox",
    "CoxPH causes",
    lambda q, Z, e: sp.CoxPH.fit(Z=Z, e=np.where(q["c"] == 1, None, e), **q),
)
add(
    "cox",
    "ProportionalOdds",
    lambda q, Z, e: sp.ProportionalOdds.fit(Z=Z, **q),
)
add(
    "cox",
    "CoxPH.fit_bayes",
    lambda q, Z, e: sp.CoxPH.fit_bayes(
        Z=Z,
        priors=(
            {"beta_0": sp.prior.around(0.5, between=(0.1, 2))} if 0 else None
        ),
        **q,
    ),
)
add("cox", "AalenAdditive", lambda q, Z, e: sp.AalenAdditive.fit(Z=Z, **q))
add(
    "cox",
    "CoxAalen",
    lambda q, Z, e: sp.CoxAalen.fit(Z=Z, X=np.zeros((len(Z), 0)), **q),
)
add(
    "cox",
    "DiscreteTimeRegression",
    lambda q, Z, e: sp.DiscreteTimeRegression.fit(
        Z=Z, **dict(q, x=np.ceil(q["x"]))
    ),
)
# competing risks
E_ = lambda q, e: np.where(q["c"] == 1, None, e)
add(
    "cr",
    "CompetingRisks",
    lambda q, Z, e: sp.CompetingRisks.fit(e=E_(q, e), **q),
)
add(
    "cr",
    "ParametricCompetingRisks",
    lambda q, Z, e: sp.ParametricCompetingRisks.fit(e=E_(q, e), **q),
)
add(
    "cr",
    "ParametricCompetingRisks.fit_bayes",
    lambda q, Z, e: sp.ParametricCompetingRisks.fit_bayes(
        e=E_(q, e), priors=None, **q
    ),
)
add(
    "cr",
    "ParametricCompetingRisksRegression",
    lambda q, Z, e: sp.ParametricCompetingRisksRegression.fit(
        Z=Z, e=E_(q, e), **q
    ),
)
add(
    "cr",
    "ParametricCompetingRisksRegression.fit_bayes",
    lambda q, Z, e: sp.ParametricCompetingRisksRegression.fit_bayes(
        Z=Z, e=E_(q, e), **q
    ),
)
for M in ("Cox", "Fine-Gray"):
    add(
        "cr",
        "CompetingRisksProportionalHazards " + M,
        lambda q, Z, e, M=M: sp.CompetingRisksProportionalHazards.fit(
            Z=Z, e=E_(q, e), model=M, **q
        ),
    )
add(
    "cr",
    "FineGray",
    lambda q, Z, e: sp.FineGray.fit(Z=Z, e=E_(q, e), event="a", **q),
)
add(
    "cr",
    "CompetingRisksFrailty",
    lambda q, Z, e: sp.CompetingRisksFrailty.fit(
        Z=Z, e=E_(q, e), groups=np.arange(len(Z)) % 6, **q
    ),
)
add(
    "cr",
    "DiscreteTimeCompetingRisks",
    lambda q, Z, e: sp.DiscreteTimeCompetingRisks.fit(
        Z=Z, e=E_(q, e), **dict(q, x=np.ceil(q["x"]))
    ),
)
# joint, ageing, ml
add(
    "joint",
    "WeibullJointPH",
    lambda q, Z, e: sp.WeibullJointPH.fit(
        markers=[
            (
                np.arange(1, 4) * 0.3 * np.min(np.atleast_1d(v)),
                1 + 0.1 * j % 3 + np.arange(3) * 0.1,
            )
            for j, v in enumerate(q["x"])
        ],
        **q,
    ),
)
if __name__ == "__main__":
    for g in sys.argv[1].split(","):
        for name, fit, k in G[g]:
            compare(name, fit, **k)

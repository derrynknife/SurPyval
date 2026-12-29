import sys, copy, numpy as np, surpyval as sp, surpyval.recurrent as rec
from law import *
from fits import call, close

part = int(sys.argv[1])
out = open(f"{sys.argv[2]}/models_{part}.txt", "w")
J = [0]


def say(*a):
    out.write(" | ".join(map(str, a)) + "\n")
    out.flush()


def nll(m):
    for a in ("neg_ll", "_neg_ll"):
        v = getattr(m, a, None)
        if callable(v):
            try:
                return float(v())
            except TypeError:
                continue
        if v is not None:
            return float(v)
    v = getattr(m, "log_likelihood", None)
    return float("nan") if v is None else -float(v() if callable(v) else v)


def cmp(tag, ours, twins, looks=()):
    J[0] += 1
    if J[0] % 4 != part:
        return
    a, ea, wa = call(ours)
    for mode, t in twins:
        b, eb, wb = call(t)
        tg = (*tag, mode)
        if (ea is None) != (eb is None):
            say(
                *tg,
                "REFUSED",
                ea,
                "//",
                eb,
                wa[:1],
                "their words",
                wb[:1],
                (
                    mb
                    if 0
                    else getattr(b, "maximum", None) if b is not None else None
                ),
            )
            continue
        if ea:
            continue
        la, lb = nll(a), nll(b)
        ma, mb = getattr(a, "maximum", None), getattr(b, "maximum", None)
        if mb == "verified":
            say(*tg, "VERIFIED?", ma, mb)
        if lb > la + 1e-4 * max(1, abs(la)):
            say(*tg, "LOWER", la, lb, ma, mb, wb[:1])
            continue
        if lb < la - 1e-4 * max(1, abs(la)):
            say(*tg, "HIGHER", la, lb, ma, mb)
            continue
        if wa and not wb and ma != "verified":
            say(*tg, "SILENT", ma, mb, wa[0][:150])
        if "no finite maximum" in (ma, mb):
            continue
        for w, f in looks:
            u, eu, wu = call(lambda: f(a))
            v, ev, wv = call(lambda: f(b))
            if (eu is None) != (ev is None):
                say(*tg, w, "REFUSED", eu, "//", ev)
            elif eu is None and not close(np.ravel(u), np.ravel(v), 2e-2):
                say(
                    *tg,
                    w,
                    "DIFFERS",
                    np.ravel(u)[:4],
                    np.ravel(v)[:4],
                    "told" if wv else "SILENT",
                )


r = np.random.default_rng(5)
N = 40
Z = np.column_stack([r.integers(0, 2, N), r.normal(size=N)]).astype(float)
FAM = (
    "Weibull",
    "Exponential",
    "Normal",
    "LogNormal",
    "Gamma",
    "Gumbel",
    "GumbelLEV",
    "Logistic",
    "LogLogistic",
    "Rayleigh",
    "Gompertz",
    "ExpoWeibull",
    "InverseGaussian",
    "BirnbaumSaunders",
)


def tw(n, g, modes=("class", "object")):
    return [(m, (lambda m: lambda: g(mine(n, m)))(m)) for m in modes]


z = [[1.0, 0.2]]
for n in FAM:
    F = getattr(sp, n)
    x = (10 * r.weibull(1.8, N) + 1) * np.exp(-0.3 * Z[:, 0])
    hi = np.quantile(x, 0.8)
    xc, c = np.minimum(x, hi), (x > hi).astype(int)
    at = [float(np.median(x))]
    lk = [
        ("sf", lambda m: m.sf(at, z)),
        ("hf", lambda m: m.hf(at, z)),
        ("qf", lambda m: m.qf([0.3], z)),
        ("cb", lambda m: m.cb(at, z)),
        ("lr", lambda m: m.cb(at, z, method="lr")),
        ("beta", lambda m: np.asarray(m.params)[-2:]),
        ("mean", lambda m: m.mean(z)),
        (
            "ci",
            lambda m: np.asarray(
                m.param_cb(m.parameter_names[-1], method="lr")
            ),
        ),
    ]
    for kind in ("PH", "AFT", "PO", "AH", "Distributional"):
        R = getattr(sp, kind)
        for dn, d in (
            ("right", dict(x=xc, c=c)),
            ("late", dict(x=x, tl=x * 0.3)),
            ("interval", dict(xl=np.floor(x), xr=np.floor(x) + 1)),
            ("few", dict(x=x[:6])),
        ):
            g = lambda L, R=R, d=d, zz=Z[: len(d.get("x", x))]: (
                R(L).fit(Z=zz, **d)
                if kind != "Distributional"
                else R(L).fit(
                    d.get("x"),
                    Z=zz,
                    **{k: v for k, v in d.items() if k != "x"},
                )
            )
            cmp(
                (kind, n, dn),
                lambda: g(F),
                tw(n, g, ("class", "object") if dn == "right" else ("class",)),
                lk if dn == "right" else lk[:1],
            )
    e = np.where(c == 1, None, np.where(r.random(N) < 0.5, "a", "b"))
    cmp(
        ("causes", n),
        lambda: sp.ParametricCompetingRisks.fit(xc, e, c=c, dist=F),
        tw(n, lambda L: sp.ParametricCompetingRisks.fit(xc, e, c=c, dist=L)),
        [
            ("sf", lambda m: m.sf(at)),
            ("cif", lambda m: m.cif(at, "a")),
            ("cb", lambda m: m.cb(at)),
        ],
    )
    cmp(
        ("mixture", n),
        lambda: sp.MixtureModel.fit(x=x, dist=F, m=2),
        tw(n, lambda L: sp.MixtureModel.fit(x=x, dist=L, m=2)),
        [("sf", lambda m: m.sf(at)), ("qf", lambda m: m.qf([0.3]))],
    )
    for q in ("auto", "grid", "laplace"):
        if F.k < 3:
            fx = {F.parameter_names[-1]: None} if F.k > 1 else {}

            def by(L, q=q, F=F, G=None):
                p = [np.asarray(F.fit(xc, c=c).params)]
                v = back(F, p[0]) if L is not F else p[0]
                fixed = (
                    {F.parameter_names[-1]: float(v[-1])} if F.k > 1 else None
                )
                nm = F.parameter_names[0]
                k = maps(F)[0]
                pr = (
                    sp.Gamma.from_params([4.0, 4.0 / p[0][0]])
                    if F.bounds[0][0] == 0
                    else sp.Normal.from_params([p[0][0], 3.0])
                )
                if L is not F:
                    pr = (
                        sp.Gamma.from_params([4.0, 8.0 / p[0][0]])
                        if F.bounds[0][0] == 0
                        else sp.Normal.from_params([p[0][0] - 1, 3.0])
                    )
                return L.fit_bayes(
                    xc, c=c, priors={nm: pr}, fixed=fixed, method=q
                )

            cmp(
                ("bayes", n, q),
                lambda: by(F),
                tw(n, by),
                [
                    ("sf", lambda m: m.sf(at)),
                    ("qf", lambda m: m.qf([0.3])),
                    ("mean", lambda m: m.mean()),
                    ("cb", lambda m: m.cb(at)),
                ],
            )
for n in ("Weibull", "Exponential", "LogNormal", "Gamma", "LogLogistic"):
    F = getattr(sp, n)
    i = np.repeat(np.arange(8), 6)
    g = 9 * r.weibull(1.5, 48) + 0.5
    xx = np.concatenate([np.cumsum(g[i == k]) for k in range(8)])
    for K in ("GeneralizedRenewal", "GeneralizedOneRenewal", "ARA"):
        R = getattr(sp, K)
        cmp(
            (K, n),
            lambda: R.fit(xx, i=i, dist=F),
            tw(n, lambda L: R.fit(xx, i=i, dist=L)),
            [
                ("q", lambda m: np.asarray(m.params)[:1]),
                (
                    "mcf",
                    lambda m: (
                        m.mcf([20.0], random_state=1)
                        if 0
                        else m.sf_next(5.0) if hasattr(m, "sf_next") else [0]
                    ),
                ),
            ],
        )
    ii = np.repeat(np.arange(10), 4)
    xf = 10 * r.weibull(1.8, 40) * np.repeat(r.gamma(3, 1 / 3, 10), 4) + 0.5
    cmp(
        ("frailty", n),
        lambda: sp.Frailty(F).fit(xf, Z=Z, i=ii),
        tw(n, lambda L: sp.Frailty(L).fit(xf, Z=Z, i=ii)),
        [("params", lambda m: np.asarray(m.params)[-3:])],
    )
    for K in (
        "Equivalence",
        "ServiceAgeing",
        "MixtureCure",
        "PromotionTimeCure",
        "ZeroInflated",
        "JointPH",
    ):
        cmp(
            (K, n),
            lambda: getattr(sp, K)(F) and 1 / 0,
            tw(n, lambda L: getattr(sp, K)(L) and 1 / 0),
        )


def ptwin(P, mode):
    m = (
        [
            (lambda v: 2 * v) if b == (0, None) else (lambda v: v)
            for b in P.bounds
        ]
        if hasattr(P, "bounds")
        else [lambda v: 2 * v] * len(P.parameter_names)
    )

    def fn(n):
        return lambda x, *p: getattr(P, n)(x, *[f(v) for f, v in zip(m, p)])

    if mode == "object":
        L = object.__new__(type(P))
        vars(L).update(vars(P))
        for n in ("cif", "iif", "log_iif"):
            setattr(L, n, fn(n))
        return L
    d = {
        n: (lambda f: lambda s, x, *p: f(x, *p))(fn(n))
        for n in ("cif", "iif", "log_iif")
    }
    d["__module__"] = "mine"
    return type("MineP", (type(P),), d)()


for n in (
    "HPP",
    "CrowAMSAA",
    "Duane",
    "CoxLewis",
    "GoelOkumoto",
    "MusaOkumoto",
    "RayleighDefects",
    "YamadaDelayedS",
    "InflectionS",
):
    P = getattr(rec, n)
    for dn, t in (
        ("slowing", np.sort(100 * r.random(25) ** 1.7)),
        ("rising", np.sort(100 * r.random(25) ** 0.6)),
        ("few", np.array([3.0, 9.0, 50.0])),
    ):
        t = np.append(t, 100.0)
        c = np.r_[np.zeros(len(t) - 1, int), 1]
        cmp(
            ("process", n, dn),
            lambda: P.fit(t, c=c),
            [
                (m, (lambda m: lambda: ptwin(P, m).fit(t, c=c))(m))
                for m in ("class", "object")
            ],
            [
                ("cif", lambda m: m.cif([50.0])),
                (
                    "cb",
                    lambda m: (
                        m.cif_cb([50.0])
                        if hasattr(m, "cif_cb")
                        else m.cb([50.0])
                    ),
                ),
                ("lr", lambda m: m.cb([50.0], method="lr")),
            ],
        )
say("DONE")

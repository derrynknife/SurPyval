import sys, json, warnings, time, numpy as np, surpyval as sp, surpyval.recurrent as rec
from fits import data, KINDS, FAM, call

part, parts, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
f = open(f"{out}_{part}.jsonl", "w")
J = [0]


def h(v):
    if v is None:
        return None
    if isinstance(v, (list, tuple)):
        return [h(x) for x in v]
    if isinstance(v, dict):
        return {str(k): h(x) for k, x in v.items()}
    if isinstance(v, (str, bool, int)):
        return v
    try:
        return [float(x).hex() for x in np.ravel(np.asarray(v, float))]
    except Exception:
        return str(type(v))


def rec_(tag, fit, looks):
    J[0] += 1
    if J[0] % parts != part:
        return
    t = time.time()
    m, e, w = call(fit)
    s = time.time() - t
    d = dict(tag=list(map(str, tag)), e=e, w=w, s=s)
    if m is not None:
        d["m"] = [
            getattr(m, "maximum", None),
            h(getattr(m, "params", None)),
            h(getattr(m, "_neg_ll", None)),
            getattr(m, "optimizer", None),
            h(getattr(m, "maximum_gap", None)),
        ]
        for n, g in looks:
            v, ev, wv = call(lambda: g(m))
            d[n] = [h(v), ev, wv]
    f.write(json.dumps(d) + "\n")
    f.flush()


U = [
    ("sf", lambda m: m.sf([5.0, 9.0])),
    (
        "fn",
        lambda m: [m.hf([5.0]), m.df([5.0]), m.Hf([5.0]), m.qf([0.1, 0.6])],
    ),
    ("mean", lambda m: m.mean()),
    ("var", lambda m: m.var()),
    ("mrl", lambda m: m.mrl([5.0])),
    ("wald", lambda m: m.cb([5.0, 9.0])),
    ("qw", lambda m: m.quantile_cb(0.3)),
    ("pw", lambda m: [m.param_cb(p) for p in m.parameter_names]),
    ("lr", lambda m: m.cb([5.0], method="lr")),
    ("pl", lambda m: [m.param_cb(p, method="lr") for p in m.parameter_names]),
    ("exact", lambda m: m.param_cb(m.parameter_names[0], method="exact")),
    (
        "boot",
        lambda m: m.cb([5.0], method="bootstrap", n_boot=6, random_state=1),
    ),
    ("draw", lambda m: m.random(3, random_state=2)),
    (
        "chk",
        lambda m: [
            str(m.maximum_exists)[:200],
            m.maximum_check().status,
            m.maximum_check().theorem,
        ],
    ),
    ("ent", lambda m: m.entropy()),
]
ALL = FAM + ["Gauss", "Galton", "Hypoexponential"]
for n in ALL:
    F = getattr(sp, n)
    for k in KINDS:
        base = data(
            (
                n
                if n not in ("Gauss", "Galton", "Hypoexponential")
                else "Weibull"
            ),
            k,
        )
        for o in [dict()] + (
            [dict(how=h_) for h_ in ("MPS", "MSE", "MOM", "MPP")]
            + [
                dict(offset=True),
                dict(lfp=True),
                dict(zi=True),
                dict(solve=True),
            ]
            if k in ("plain", "right")
            else []
        ):
            if n == "Hypoexponential":
                o = dict(o, stages=2)
            rec_(
                (n, k, o),
                lambda: F.fit(**base, **o),
                U if not o or "how" not in o else U[:4],
            )
for n in (
    "Weibull",
    "LogNormal",
    "Normal",
    "Gamma",
    "Exponential",
    "Logistic",
):
    for mk in ("Discretize", "PromotionTime"):
        try:
            F = getattr(sp, mk)(getattr(sp, n))
        except ValueError:
            continue
        for k in ("plain", "right", "interval"):
            rec_(
                (mk, n, k),
                lambda: F.fit(
                    **data("Poisson" if mk == "Discretize" else n, k)
                ),
                U[:12],
            )
r = np.random.default_rng(5)
N = 40
Z = np.column_stack([r.integers(0, 2, N), r.normal(size=N)]).astype(float)
z = [[1.0, 0.2]]
RL = [
    ("sf", lambda m: m.sf([5.0], z)),
    ("q", lambda m: m.qf([0.3], z)),
    ("w", lambda m: m.cb([5.0], z)),
    ("lr", lambda m: m.cb([5.0], z, method="lr")),
    ("p", lambda m: m.param_cb(m.parameter_names[-1], method="lr")),
    ("mean", lambda m: m.mean(z)),
    ("chk", lambda m: [m.maximum_check().status, m.maximum_check().theorem]),
]
for n in (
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
    "Gauss",
):
    F = getattr(sp, n)
    x = (10 * r.weibull(1.8, N) + 1) * np.exp(-0.3 * Z[:, 0])
    hi = np.quantile(x, 0.8)
    xc, c = np.minimum(x, hi), (x > hi).astype(int)
    for kind in ("PH", "AFT", "PO", "AH", "Distributional"):
        for dn, d in (
            ("right", dict(x=xc, c=c)),
            ("late", dict(x=x, tl=x * 0.3)),
            ("interval", dict(xl=np.floor(x), xr=np.floor(x) + 1)),
        ):
            rec_(
                (kind, n, dn),
                lambda: getattr(sp, kind)(F).fit(Z=Z, **d),
                RL if dn == "right" else RL[:3],
            )
    e = np.where(c == 1, None, np.where(r.random(N) < 0.5, "a", "b"))
    rec_(
        ("causes", n),
        lambda: sp.ParametricCompetingRisks.fit(xc, e, c=c, dist=F),
        [
            ("sf", lambda m: m.sf([5.0])),
            ("cb", lambda m: m.cb([5.0])),
            ("lr", lambda m: m.cb([5.0], method="lr")),
        ],
    )
    rec_(
        ("mix", n),
        lambda: sp.MixtureModel.fit(x=x, dist=F, m=2),
        [("sf", lambda m: m.sf([5.0]))],
    )
    for q in ("auto", "grid", "laplace"):
        rec_(
            ("bayes", n, q),
            lambda: F.fit_bayes(xc, c=c, method=q),
            [
                ("sf", lambda m: m.sf([5.0])),
                ("cb", lambda m: m.cb([5.0])),
                ("q", lambda m: m.qf([0.3])),
            ],
        )
    if n in ("Weibull", "LogNormal", "Exponential", "Gamma"):
        i = np.repeat(np.arange(8), 5)
        rec_(
            ("g1", n),
            lambda: sp.GeneralizedRenewal.fit(
                np.concatenate([np.cumsum(x[i == j]) for j in range(8)]),
                i=i,
                dist=F,
            ),
            [],
        )
        rec_(("frail", n), lambda: sp.Frailty(F).fit(x, Z=Z, i=i), [])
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
        ("slow", np.sort(100 * r.random(25) ** 1.7)),
        ("rise", np.sort(100 * r.random(25) ** 0.6)),
        ("few", np.array([3.0, 9.0, 50.0])),
    ):
        t = np.append(t, 100.0)
        c = np.r_[np.zeros(len(t) - 1, int), 1]
        for W, w in (
            (lambda q: q, "plain"),
            (lambda q: rec.ChangePoint(q, tau=40.0), "cp"),
        ):
            rec_(
                ("proc", n, dn, w),
                lambda: W(P).fit(t, c=c),
                [
                    ("cif", lambda m: m.cif([50.0])),
                    ("cb", lambda m: m.cb([50.0])),
                    ("lr", lambda m: m.cb([50.0], method="lr")),
                    (
                        "chk",
                        lambda m: [
                            str(m.maximum_exists)[:200],
                            m.maximum_check().status,
                            m.maximum_check().theorem,
                        ],
                    ),
                ],
            )
f.write('{"done":1}\n')

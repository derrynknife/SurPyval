"""Each family against a law of the user's that is the same with its parameters measured otherwise."""

import sys, json, time, warnings, signal, numpy as np, surpyval as sp
from law import *  # noqa


class Late(Exception):
    pass


def stop(*a):
    raise Late("60 s")


signal.signal(signal.SIGALRM, stop)
FAM = [
    n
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
        "ExpoWeibull",
        "InverseGaussian",
        "BirnbaumSaunders",
        "Beta",
        "GeneralizedGamma",
        "GeneralizedF",
        "Uniform",
        "Beta4",
        "Poisson",
        "Geometric",
        "NegativeBinomial",
        "BetaGeometric",
        "DiscreteWeibull",
        "Binomial",
        "Bernoulli",
    )
    if hasattr(sp, n)
]


def data(name, kind):
    r = np.random.default_rng([3, len(name)])
    n = 30
    F = getattr(sp, name)
    if F.discrete:
        x = np.minimum(r.negative_binomial(3, 0.3, n) + 1, 25).astype(float)
    elif name in ("Beta", "Beta4"):
        x = r.beta(2, 3, n)
    else:
        x = 10 * r.weibull(1.7, n) + 1
    if name in ("Bernoulli",):
        x = r.integers(0, 2, n).astype(float)
    if name == "Binomial":
        x = r.binomial(10, 0.4, n).astype(float)
    hi = np.quantile(x, 0.8)
    d = dict(x=x)
    if kind == "right":
        d = dict(x=np.minimum(x, hi), c=(x > hi).astype(int))
    if kind == "mixed":
        c = r.choice([0, 0, 1, -1], n)
        d = dict(x=x, c=c)
    if kind == "interval":
        d = dict(
            xl=(
                np.floor(x)
                if not name.startswith("Beta")
                else np.floor(x * 5) / 5
            ),
            xr=(
                np.floor(x) + 1
                if not name.startswith("Beta")
                else np.floor(x * 5) / 5 + 0.2
            ),
        )
    if kind == "late":
        t = x * r.uniform(0, 0.5, n)
        t = np.floor(t) if F.discrete else t
        d = dict(x=x, tl=t)
    if kind == "window":
        d = dict(
            x=x,
            tl=np.min(x) * 0.5 if not F.discrete else 0,
            tr=np.max(x) * 1.2 + F.discrete,
        )
    if kind == "weights":
        d = dict(x=x, w=r.uniform(0.5, 2, n))
    if kind == "counts":
        d = dict(x=x, n=r.integers(1, 4, n))
    if kind == "one time":
        d = dict(x=[5.0] * 4 if not name.startswith("Beta") else [0.5] * 4)
    if kind == "all running":
        d = dict(x=x, c=np.ones(n, int))
    if kind == "two":
        d = dict(x=x[:2] if x[0] != x[1] else [x[0], x[0] + 1])
    return d


KINDS = [
    "plain",
    "right",
    "mixed",
    "interval",
    "late",
    "window",
    "weights",
    "counts",
    "one time",
    "all running",
    "two",
]


def call(f):
    signal.alarm(60)
    with warnings.catch_warnings(record=True) as r:
        warnings.simplefilter("always")
        try:
            v = f()
            e = None
        except Late:
            v = None
            e = "LATE"
        except Exception as x:
            v = None
            e = type(x).__name__ + ": " + str(x)[:160]
        finally:
            signal.alarm(0)
    return (
        v,
        e,
        [
            str(w.message)[:200]
            for w in r
            if "is the name of" not in str(w.message)
        ],
    )


def close(a, b, tol):
    if isinstance(a, dict):
        return True
    a, b = np.asarray(a, float), np.asarray(b, float)
    return a.shape == b.shape and np.all(
        (
            np.abs(a - b)
            <= tol * np.maximum(1e-3, np.maximum(np.abs(a), np.abs(b)))
        )
        | (a == b)
        | (np.isnan(a) & np.isnan(b))
    )


if __name__ == "__main__":
    part, parts, mode = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    out = open(f"{sys.argv[4]}/fits_{mode}_{part}.txt", "w")
    j = 0

    def say(*a):
        out.write(" | ".join(map(str, a)) + "\n")
        out.flush()

    for name in FAM:
        F = getattr(sp, name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            L = mine(name, mode)
        for kind in KINDS:
            j += 1
            if j % parts != part:
                continue
            d = data(name, kind)
            opts = [dict()] + (
                [dict(how=h) for h in ("MPS", "MSE", "MOM", "MPP")]
                + [dict(offset=True), dict(lfp=True), dict(zi=True)]
                if kind in ("plain", "right")
                else []
            )
            for o in opts:
                a, ea, wa = call(lambda: F.fit(**d, **o))
                b, eb, wb = call(lambda: L.fit(**d, **o))
                tag = (name, kind, o)
                if (ea is None) != (eb is None):
                    say(
                        *tag,
                        "REFUSED",
                        ea,
                        "//",
                        eb,
                        "ours max",
                        a and a.maximum,
                        "twin max",
                        b and b.maximum,
                    )
                    continue
                if ea:
                    if ea.split(":")[0] != eb.split(":")[0]:
                        say(*tag, "OTHER REFUSAL", ea, "//", eb)
                    continue
                if wa and not wb and a.maximum != "verified":
                    say(*tag, "SILENT", a.maximum, b.maximum, wa[0][:110])
                if o.get("how") in ("MOM", "MPP"):
                    if not wb:
                        say(*tag, "NOT TOLD")
                    continue
                la, lb = a.neg_ll() if o.get("how") is None else 0, (
                    b.neg_ll() if o.get("how") is None else 0
                )
                if not (lb <= la + 1e-5 * max(1, abs(la))):
                    say(*tag, "LOWER", la, lb, a.maximum, b.maximum, wb[:1])
                    continue
                if a.maximum in (
                    "no finite maximum",
                    "unverified",
                ) or b.maximum in ("no finite maximum", "unverified"):
                    if a.maximum != b.maximum:
                        say(*tag, "LABEL", a.maximum, b.maximum, wb[:1])
                    continue
                if lb < la - 1e-5 * max(1, abs(la)):
                    say(*tag, "HIGHER", la, lb, a.maximum)
                    continue
                xs = np.unique(
                    np.quantile(d.get("x", d.get("xl")), [0.1, 0.5, 0.9])
                )
                if not close(a.sf(xs), b.sf(xs), 2e-3):
                    say(*tag, "SF", a.sf(xs), b.sf(xs))
                for what, f in (
                    ("mean", lambda m: m.mean()),
                    ("qf", lambda m: m.qf([0.1, 0.6])),
                    ("hf", lambda m: m.hf(xs)),
                    ("df", lambda m: m.df(xs)),
                    ("mrl", lambda m: m.mrl(xs[1:2])),
                    ("var", lambda m: m.var()),
                    ("entropy", lambda m: m.entropy()),
                    ("cs", lambda m: m.cs(xs[:1], xs[:1])),
                    ("moment", lambda m: m.moment(2)),
                    ("rmst", lambda m: m.rmst(float(xs[-1]))),
                ):
                    if o.get("how") or kind not in ("plain", "right"):
                        break
                    u, eu, _ = call(lambda: f(a))
                    v, ev, _ = call(lambda: f(b))
                    if (eu is None) != (ev is None):
                        say(*tag, what, "REFUSED", eu, "//", ev)
                    elif eu is None and not close(u, v, 5e-3):
                        say(*tag, what, "DIFFERS", u, v)
                if o and "how" in o:
                    continue
                ms = ["wald"] + (["lr"] if not o else [])
                for q in ms:
                    for what, f in (
                        ("cb", lambda m: m.cb(xs[1:2], method=q)),
                        ("qcb", lambda m: m.quantile_cb(0.3, method=q)),
                        ("mcb", lambda m: m.mean_cb(method=q)),
                    ) + tuple(
                        (
                            f"p{i}",
                            (
                                lambda i: lambda m: np.asarray(
                                    m.param_cb(
                                        m.dist.parameter_names[i], method=q
                                    ),
                                    float,
                                )
                            )(i),
                        )
                        for i in range(F.k)
                    ):
                        if q == "lr" and what == "mcb":
                            continue
                        u, eu, wu = call(lambda: f(a))
                        v, ev, wv = call(lambda: f(b))
                        if (eu is None) != (ev is None):
                            say(*tag, q, what, "REFUSED", eu, "//", ev)
                            continue
                        if eu:
                            continue
                        if what[0] == "p":
                            v = [
                                maps(F)[int(what[1:])][0](t)
                                for t in np.ravel(v)
                            ]
                            v = np.sort(v)
                            u = np.sort(np.ravel(u))
                        if not close(np.ravel(u), np.ravel(v), 2e-2):
                            say(
                                *tag,
                                q,
                                what,
                                "DIFFERS",
                                np.ravel(u),
                                np.ravel(v),
                                "told" if wv else "SILENT",
                            )
                        if wu and not wv:
                            say(*tag, q, what, "SILENT", wu[0][:140])
    say("DONE")

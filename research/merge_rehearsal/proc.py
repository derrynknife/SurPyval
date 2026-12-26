import warnings

warnings.simplefilter("ignore")
from surpyval import recurrent as r

X = [1, 2, 3, 4, 6, 9, 14, 30]


def told(f):
    try:
        m = f()
    except Exception as e:
        return type(e).__name__, str(e)[:90].replace("Weird", "")
    try:
        c = m.maximum_check()
        c = c.status, c.theorem, c.exists_theorem
    except Exception as e:
        c = str(e)[:60]
    return (
        m.maximum,
        m.maximum_exists,
        c,
        round(m.neg_ll(), 5) if hasattr(m, "neg_ll") else None,
    )


for n in (
    "HPP",
    "CrowAMSAA",
    "Duane",
    "CoxLewis",
    "GoelOkumoto",
    "YamadaDelayedS",
    "RayleighDefects",
    "MusaOkumoto",
    "InflectionS",
):
    o = getattr(r, n)
    mine = type("Weird_", (type(o),), {"__module__": "mine"})()
    for k, f in (
        ("fit", lambda d: d.fit(X)),
        ("late", lambda d: d.fit(X, tl=0.5)),
        ("change", lambda d: r.ChangePoint(d, tau=5.0).fit(X)),
        ("search", lambda d: r.ChangePoint(d).fit(X)),
        ("ARI", lambda d: r.ARI(d).fit(X)),
        (
            "PI",
            lambda d: r.ProportionalIntensity(d).fit(
                X + X, Z=[0] * 8 + [1] * 8, i=[1] * 8 + [2] * 8
            ),
        ),
    ):
        a, b = told(lambda: f(o)), told(lambda: f(mine))
        if a != b or n == "CrowAMSAA":
            print("same" if a == b else "DIFF", n, k, "\n  ", a, "\n  ", b)
print("done")

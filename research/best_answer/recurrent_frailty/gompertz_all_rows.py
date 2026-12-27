"""Every kind of row x window x counts or weights, beside dev: one-sample, PH, AFT, PO, AH, (penalised) frailty with a Gompertz."""

import numpy as np, warnings, surpyval as sp, sys, json, time

warnings.simplefilter("ignore")
G = sp.Gompertz
np.seterr(all="ignore")
part = int(sys.argv[1])
out = open(sys.argv[2], "w")
I = np.inf


def ll(q):
    v = q._neg_ll
    return -float(v() if callable(v) else v)


for s in range(8):
    if s % 4 != part:
        continue
    r = np.random.default_rng([2374, 10, s])
    n = [12, 24][s % 2]
    a = [-0.06, 0.08][(s // 2) % 2]
    N = 80 * n
    arg = 1 + a * r.exponential(1, N) / 0.06
    y = np.where(arg > 0, np.log(np.maximum(arg, 1e-300)) / a, 1e9)
    W = np.round(r.uniform(12, 50, N)) + 1
    L = np.round(r.uniform(0, 5, N) * (r.random(N) < 0.5), 1)
    k0 = np.flatnonzero((y < W - 1) & (y > L + 0.2))[:n]
    y, W, L = np.round(y[k0], 1) + 0.1, W[k0], L[k0]
    lo = np.maximum(np.floor(y / 3) * 3, L)
    hi = np.minimum(np.floor(y / 3) * 3 + 3, W)
    half = np.arange(n) % 2 == 0
    quarter = np.arange(n) % 4 == 0
    Z = r.normal(size=(n, 1))
    g = np.arange(n) % 6
    cnt = r.integers(1, 4, n)
    w = np.round(r.uniform(0.5, 2, n), 2)
    R = {
        "exact": (y, 0 * half),
        "left": (y, np.where(quarter, -1, 0)),
        "running": (y, np.where(quarter, 1, 0)),
        "interval": (np.column_stack([lo, hi]), np.full(n, 2)),
        "mixed": (
            np.where(
                half[:, None],
                np.column_stack([lo, hi]),
                np.column_stack([y, y]),
            ),
            np.where(half, 2, np.where(quarter, 1, 0)),
        ),
    }
    for rn, (x, c) in R.items():
        open_ = np.where(c == 1, I, W)
        for wn, win in {
            "none": {},
            "tl": dict(tl=L),
            "tr": dict(tr=open_),
            "both": dict(tl=L, tr=open_),
        }.items():
            for cn, cw in {"1": {}, "n": dict(n=cnt), "w": dict(w=w)}.items():
                for k in (1.0, 1e3, 1e-3):
                    d = {
                        "x": x * k,
                        "c": c,
                        **{q: v * k for q, v in win.items()},
                        **cw,
                    }
                    F = {"plain": lambda: G.fit(**d)}
                    if k != 1e-3 or cn == "1":
                        F.update(
                            lfp=lambda: G.fit(**d, lfp=True),
                            PH=lambda: sp.PH(G).fit(Z=Z, **d),
                            AH=lambda: sp.AH(G).fit(Z=Z, **d),
                        )
                    if cn == "1":
                        F.update(
                            AFT=lambda: sp.AFT(G).fit(Z=Z, **d),
                            PO=lambda: sp.PO(G).fit(Z=Z, **d),
                            MPS=lambda: G.fit(**d, how="MPS"),
                        )
                    if wn in ("none", "tl") and cn != "w":
                        F.update(
                            pen=lambda: sp.Frailty(G).fit(
                                Z=Z, groups=g, penalizer=0.1, **d
                            ),
                            fr=lambda: sp.Frailty(G).fit(Z=Z, groups=g, **d),
                        )
                    for nm, f in F.items():
                        t = time.time()
                        try:
                            q = f()
                            v = [
                                ll(q),
                                str(q.maximum),
                                np.ravel(np.asarray(q.params, float)).tolist(),
                            ]
                        except Exception as e:
                            v = [
                                None,
                                type(e).__name__ + " " + str(e)[:80],
                                None,
                            ]
                        out.write(
                            json.dumps(
                                [
                                    f"{s}|{rn}|{wn}|{cn}",
                                    nm,
                                    k,
                                    *v,
                                    0,
                                    time.time() - t,
                                ]
                            )
                            + "\n"
                        )
                        out.flush()

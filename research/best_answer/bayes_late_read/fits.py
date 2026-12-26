import numpy as np, warnings, surpyval as sp, sys, time

X = np.array([4, 5, 5.5, 6, 7.0])
C0 = np.array([0, 0, 0, 1, 0])
N, G = sp.Normal, sp.Gamma
pr = {
    "Gumbel": [N.from_params([5, 3]), G.from_params([2, 2])],
    "Weibull": [G.from_params([4, 0.7]), G.from_params([2, 0.4])],
    "Gompertz": [G.from_params([2, 2]), G.from_params([1, 50])],
    "Logistic": [N.from_params([5, 3]), G.from_params([2, 2])],
    "GumbelLEV": [N.from_params([-5, 3]), G.from_params([2, 2])],
}


def run(tag, f):
    s = time.perf_counter()
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m = f()
            at = -5.0 if "LEV" in tag else 5.0
            r = np.round(
                [float(m.sf([at])[0]), *np.ravel(m.cri([at], on="sf"))], 4
            ).tolist()
        except Exception as e:
            r = f"{type(e).__name__}: {str(e)[:110]}"
    print(
        tag,
        r,
        [str(q.message)[:70] for q in w][:2],
        round(time.perf_counter() - s, 1),
        flush=True,
    )


for name, ps in pr.items():
    d = getattr(sp, name)
    P = dict(zip(d.parameter_names, ps))
    for meth in ("grid", "laplace"):
        for lfp in (False, True):
            for e, end in (
                (None, None),
                (13.0, np.inf),
                (24.0, np.inf),
                (24.0, 26.0),
                (60.0, np.inf),
                (400.0, np.inf),
            ):
                x, c = X, C0
                tl = np.full(5, -np.inf)
                tr = np.full(5, np.inf)
                if e:
                    x = np.r_[X, e + 0.5]
                    c = np.r_[C0, -1]
                    tl = np.r_[tl, e]
                    tr = np.r_[tr, end]
                if "LEV" in name:
                    x, c, tl, tr = -x, -c, -tr, -tl
                Q = dict(P)
                if lfp:
                    Q["lfp_p"] = sp.Beta.from_params([4, 2])
                run(
                    f"{name} {meth} lfp={lfp} {e} {end}",
                    lambda: d.fit_bayes(
                        x,
                        c,
                        tl=tl,
                        tr=tr,
                        priors=Q,
                        method=meth,
                        **({"lfp": True} if lfp else {}),
                    ),
                )

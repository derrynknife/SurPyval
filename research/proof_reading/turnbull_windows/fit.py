import pickle, sys, time, warnings, numpy as np, surpyval as sp
which, name, check = int(sys.argv[1]), sys.argv[2], len(sys.argv) > 3
res = []
def ll(m, d):
    x, R = np.r_[-np.inf, m.x], np.r_[1.0, m.R]
    F = lambda t: 1 - R[np.searchsorted(x, t, side="right") - 1]
    Fm = lambda t: 1 - R[np.maximum(np.searchsorted(x, t, side="left") - 1, 0)]
    a = np.where(d["c"] == 0, Fm(d["xl"]), F(d["xl"])); b = np.where(d["c"] == 1, F(d["tr"]), F(d["xr"]))
    b = np.where((d["c"] == 1) & np.isinf(d["tr"]), 1.0, b)
    W = np.where(np.isinf(d["tr"]), 1.0, F(d["tr"])) - np.where(np.isinf(d["tl"]), 0.0, F(d["tl"]))
    with np.errstate(all="ignore"): return float(np.sum(d["n"] * (np.log(b - a) - np.log(W))))
for kind, d in pickle.load(open("data.pkl", "rb"))[which]:
    r = dict(kind=kind)
    for est in ("Kaplan-Meier", "Fleming-Harrington"):
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); t = time.time()
            try:
                m = sp.Turnbull.fit(**d, turnbull_estimator=est)
                r[est] = dict(x=m.x, R=m.R, npmle=getattr(m, "npmle", None), max=getattr(m, "maximum", None), ll=ll(m, d), t=time.time() - t, w=[str(i.message)[:160] for i in w])
            except Exception as e: r[est] = dict(err=repr(e)[:300], t=time.time() - t)
        if check and "err" not in r[est]:
            before = m.R.copy(); t = time.time()
            try:
                with warnings.catch_warnings(record=True) as w:
                    warnings.simplefilter("always"); c = m.maximum_check()
                b = None if c.params is None else ll(type("M", (), dict(x=m.x, R=np.asarray(c.params))), d)
                r[est]["check"] = (c.status, c.by if c.status == "beaten" else c.gap, c.maximum_exists, str(c), time.time() - t, b, bool(np.array_equal(before, m.R)), [str(i.message)[:160] for i in w])
            except Exception as e: r[est]["check"] = ("ERR", repr(e)[:300], None, "", time.time() - t, None, None, [])
            if which: print(kind, est, r[est]["t"], r[est]["check"][:5], flush=True)
        elif which: print(kind, est, {k: v for k, v in r[est].items() if k not in "xR"}, flush=True)
    res.append(r); pickle.dump(res, open(name, "wb"))

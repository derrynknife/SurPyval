"""Fits of seeded data by the package on the path: a line of JSON to each."""
import json, sys, time, warnings
import numpy as np
import surpyval
from surpyval import pooled_rate
from surpyval.recurrent import (HPP, CauseSpecificFrailty, CoxLewis, CrowAMSAA, Duane,
    ProportionalIntensityNHPP, RecurrentCoxFrailty, SplineNHPP)
part, out = int(sys.argv[1]), open(sys.argv[2], "w")
def fleet(rng, G, theta, late):
    r = {k: [] for k in "xiceZt"}
    for g in range(G):
        u = rng.gamma(1/theta, theta) if theta else 1.0
        end, start, z = rng.uniform(50, 100), (rng.uniform(5, 30) if late else 0.0), rng.normal()
        ev = []
        for k, b in enumerate((1.4, 0.9)):
            lo, hi = (start/100)**b, (end/100)**b
            ev += [(a, "ab"[k]) for a in 100*rng.uniform(lo, hi, rng.poisson(3*u*np.exp(.4*z)*(hi-lo)))**(1/b)]
        ev.sort(); n = len(ev) + 1
        r["x"] += [a for a, _ in ev] + [end]; r["e"] += [k for _, k in ev] + [None]
        r["c"] += [0]*(n-1) + [1]; r["i"] += [g]*n; r["Z"] += [[z]]*n; r["t"] += [start]*n
    return {k: (np.array(v, dtype=object) if k == "e" else np.array(v)) for k, v in r.items()}
def run(name, call):
    t = time.perf_counter(); row = {"name": name}
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); m = call()
        p = getattr(m, "params", None)
        if p is None: p = getattr(m, "beta", None)
        row |= {"max": getattr(m, "maximum", None), "ll": float(getattr(m, "log_likelihood", np.nan)),
                "theta": float(getattr(m, "theta", np.nan)) if not hasattr(m, "theta_cluster") else None,
                "p": np.asarray(p, float).ravel().tolist() if p is not None else [float(v) for k, v in sorted(vars(m).items()) if isinstance(v, float) and k != "maximum_gap"]}
    except Exception as e:
        row |= {"error": type(e).__name__, "say": str(e)[:160]}
    row["time"] = time.perf_counter() - t
    out.write(json.dumps(row) + "\n"); out.flush()
for k in range(14):
    rng = np.random.default_rng([20270115, part, k])
    G = int(rng.choice([4, 7, 12, 20, 40])); th = float(rng.choice([0, .2, .8, 2.5])); late = bool(rng.random() < .3)
    d = fleet(rng, G, th, late); a = dict(i=d["i"], c=d["c"]) | ({"tl": d["t"]} if late else {})
    who = f"{part}.{k} G{G} th{th} {'late' if late else ''}"
    B = [CrowAMSAA, Duane, CoxLewis][k % 3]
    for f in ("gamma", "lognormal", "inverse_gaussian", "positive_stable"):
        run(f"{who} {B.name} {f}", lambda: B.fit(d["x"], frailty=f, **a))
        run(f"{who} PI {B.name} {f}", lambda: ProportionalIntensityNHPP.fit(d["x"], d["Z"], baseline=B, frailty=f, **a))
    site = {g: g // 2 for g in range(G)}
    run(f"{who} {B.name} sites", lambda: B.fit(d["x"], frailty="gamma", cluster=site, **a))
    run(f"{who} {B.name} nested", lambda: B.fit(d["x"], frailty="gamma", cluster=site, nested=True, **a))
    run(f"{who} spline", lambda: ProportionalIntensityNHPP.fit(d["x"], d["Z"], baseline=SplineNHPP(1), frailty="gamma", **a))
    run(f"{who} PI spline", lambda: ProportionalIntensityNHPP.fit(d["x"], d["Z"], baseline=SplineNHPP(1), **a))
    run(f"{who} cause", lambda: CauseSpecificFrailty.fit(d["x"], Z=d["Z"], e=d["e"], baseline={"a": B, "b": HPP}, **a))
    for f in ("gamma", "lognormal"):
        run(f"{who} Cox {f}", lambda: RecurrentCoxFrailty.fit(d["x"], d["Z"], family=f, **a))
    run(f"{who} Cox held", lambda: RecurrentCoxFrailty.fit(d["x"], d["Z"], theta=.5, **a))
    T = rng.integers(1, 40, G); q = rng.beta(1, 4, G)
    run(f"{who} pooled probability", lambda: pooled_rate(rng.binomial(T, q), T, kind="probability", method="MLE", n_boot=10))
    run(f"{who} pooled rate", lambda: pooled_rate(rng.poisson(T * q), T, kind="rate", method="MLE", n_boot=10))

"""Random proportional hazards fits with limits on the coefficients, against a
box-constrained search of scipy's (many starts, scaled). `run OUT SEED N` in a
checkout; `compare NEW OLD`."""
import json, sys, time, warnings
import numpy as np

def cases(seed, n):
    rng = np.random.default_rng([20261226, 31, seed])
    for i in range(n):
        m = int(rng.choice([8, 15, 40, 150])); q = int(rng.integers(1, 3)); size = 10.0 ** rng.choice([-3, -1, 0, 0, 2, 5], q)
        Z = np.where(rng.random(q) < 0.5, rng.integers(0, 2, (m, q)), rng.normal(size=(m, q)))
        beta = rng.normal(size=q); x = np.round(10 * (rng.exponential(size=m) * np.exp(-Z @ beta)) ** (1 / rng.choice([1.0, 2.0])) + 0.01, 3)
        c = (rng.random(m) < rng.choice([0, 0.3])).astype(int)
        lim = [(None if rng.random() < 0.25 else -w, None if rng.random() < 0.25 else w * float(rng.choice([1, 0.5]))) for w in 10.0 ** rng.uniform(-1.5, 1, q)]
        bounds = tuple((None if a is None else a / s, None if b is None else b / s) for (a, b), s in zip(lim, size))
        yield dict(i=i, dist=str(rng.choice(["Weibull", "Exponential", "Rayleigh", "LogNormal", "LogLogistic", "Logistic", "Gompertz"])), own=bool(rng.random() < 0.6), x=x, Z=Z * size, c=c, bounds=bounds, size=size)

def run(out, seed, n):
    sys.path.insert(0, "."); import autograd.numpy as anp, surpyval as s
    from scipy.optimize import minimize
    from surpyval.univariate.regression._fit_skeleton import LogLinearPhi
    def ratio(Z, *params): return anp.exp(anp.dot(Z, anp.array(params)))
    rows = []
    for d in cases(seed, n):
        q = d["Z"].shape[1]; row = dict(i=d["i"], what=f'{d["dist"]} own={d["own"]} n={len(d["x"])} size={d["size"].tolist()} bounds={d["bounds"]}')
        f = s.ProportionalHazardsFitter("m", getattr(s, d["dist"]), LogLinearPhi.phi if d["own"] else ratio, "m", phi_bounds=d["bounds"], phi_param_map={f"beta_{j}": j for j in range(q)}, phi_init=lambda Z: np.zeros(Z.shape[1]))
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); t = time.perf_counter()
            try: m = f.fit(d["x"], Z=d["Z"], c=d["c"])
            except Exception as e: row["error"] = f"{type(e).__name__}: {e}"[:150]; rows.append(row); continue
            row["ms"] = 1e3 * (time.perf_counter() - t)
        row.update(params=m.params.tolist(), ll=-float(m.neg_ll()), maximum=m.maximum, said=[str(v.message)[:160] for v in w])
        k = m.k_dist; pos = np.array([b[0] == 0 for b in m.distribution.bounds]); u = np.concatenate([d["size"] ** -1.0])
        def fun(v):
            with np.errstate(all="ignore"): val = f.neg_ll(m.data, *np.where(pos, np.exp(np.clip(v[:k], -60, 60)), v[:k]), *(v[k:] * u))
            return float(val) if np.isfinite(val) else 1e10
        base = np.where(pos, np.log(np.maximum(m.params[:k], 1e-20)), m.params[:k]); box = [(None, None)] * k + [(None if a is None else a / g, None if b is None else b / g) for (a, b), g in zip(d["bounds"], u)]
        best = None
        for start in (m.params[k:] / u, np.zeros(q)):
            r = minimize(fun, np.r_[base, start], method="L-BFGS-B", bounds=box, options=dict(maxiter=2000, ftol=1e-15, gtol=1e-9))
            if best is None or r.fun < best.fun: best = r
        row["other"] = -float(best.fun); row["on"] = [int(j) for j in range(q) if (box[k + j][1] is not None and best.x[k + j] > box[k + j][1] - 1e-5) or (box[k + j][0] is not None and best.x[k + j] < box[k + j][0] + 1e-5)]
        rows.append(row)
    json.dump(dict(file=s.__file__, rows=rows), open(out, "w"))

def compare(new, old):
    from collections import Counter
    a, b = (json.load(open(f)) for f in (new, old)); n = Counter(); print(a["file"], b["file"], len(a["rows"]))
    for p, q in zip(a["rows"], b["rows"]):
        if "error" in p or "error" in q: n[f'{"refused" if "error" in p else "fitted"}, before {"refused" if "error" in q else "fitted"}'] += 1; ("error" in p) and print("ERROR", p["what"], p["error"]); 
        if "error" in p: continue
        if "error" not in q:
            n["lower than dev" if p["ll"] < q["ll"] - 1e-7 else "higher" if p["ll"] > q["ll"] + 1e-7 else "as high"] += 1
            if p["ll"] < q["ll"] - 1e-7: print("LOWER", p["what"], p["ll"] - q["ll"], p["maximum"], q["maximum"])
        short = p["other"] - p["ll"]; n["short of the other search" if short > 1e-6 else "not short of it"] += 1
        says = any("you gave" in t for t in p["said"]); runs = any("No finite" in t for t in p["said"])
        n[f'on a limit {bool(p["on"])}, says so {says}, {p["maximum"]}'] += 1
        if short > 1e-6 or says != bool(p["on"]) or runs: print("LOOK", p["i"], p["what"], "short %.2e" % short, p["on"], np.round(p["params"], 8).tolist(), p["maximum"], [t[:110] for t in p["said"]])
    t = [(p["ms"], q["ms"]) for p, q in zip(a["rows"], b["rows"]) if "ms" in p and "ms" in q]; print(dict(n)); print("time", np.sum(t, 0).round(), np.median([x / y for x, y in t]).round(2))

if __name__ == "__main__": run(sys.argv[2], int(sys.argv[3]), int(sys.argv[4])) if sys.argv[1] == "run" else compare(*sys.argv[2:4])

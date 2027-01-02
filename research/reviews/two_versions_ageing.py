"""The same fits by two checkouts: equivalent time scales, service ageing and
one-sample fits. `cd CHECKOUT; python two_versions_ageing.py run PART OUT SEED REPS`
in each, then `two_versions_ageing.py compare NEW OLD ...`. Seeds are fixed in the
data's own order, so that each fit is of the same data in both."""
import json, sys, time, warnings
import numpy as np

FAMILIES = ("Weibull", "LogNormal", "LogLogistic", "Exponential", "Gamma")

def equivalence(s, rng):
    for name in FAMILIES:
        for kind in ("exact", "right", "mixed", "late", "few", "inspected", "Z", "zeros", "small k"):
            n = int(rng.integers(3, 7)) if kind == "few" else int(rng.choice([12, 30, 80, 200]))
            use = rng.choice([0.05, 0.3, 1.0, 3.0], n) if kind != "small k" else rng.uniform(0.2, 1, n)
            k = 0.02 if kind == "small k" else rng.choice([0.3, 1.0, 5.0])
            h = np.round(10 * rng.weibull(1.8, n) / (1 + k * use) + 0.01, 3); x2 = np.round(use * h + 0.005, 3)
            c = np.zeros(n, int); more = {}
            if kind == "right": c = (rng.random(n) < 0.4).astype(int)
            if kind == "mixed": c = rng.choice([0, 0, 0, 1, -1], n)
            if kind == "inspected": c = rng.choice([1, -1], n)
            if kind == "late":
                c = (rng.random(n) < 0.3).astype(int); u = rng.uniform(0, 0.6, n) * (rng.random(n) < 0.5)
                more["tl"] = h * u; x2 = s.SecondaryClock(x2, tl=x2 * u)
            if kind == "zeros": x2 = np.where(rng.random(n) < 0.3, 0.0, x2)
            if kind == "Z": more["Z"] = rng.integers(0, 2, n).astype(float)
            yield f"{name} {kind} {n}", lambda f=getattr(s, name + "Equivalence"), a=(h, x2), m=dict(c=c, **more): f.fit(*a, **m)

def service(s, rng):
    for name in FAMILIES:
        for rate, fixed in (("exponential", None), ("exponential", {"b": 0.2}), ("power", None), ("power", {"p": 1.0}), ("power", {"theta": 3.0}), ("power", {"theta": 1.0})):
            for kind in ("exact", "right", "mixed", "few", "late", "tie"):
                n = int(rng.integers(2, 6)) if kind in ("few", "tie") else int(rng.choice([12, 30, 60]))
                x = np.round(8 * rng.weibull(2.5, n) + 0.5, 1); every = rng.choice([1.0, 2.0, 3.0, 5.0], n)
                services = [np.arange(e, v, e).tolist() for e, v in zip(every, x)]
                c = np.zeros(n, int); more = {}
                if kind == "right": c = (rng.random(n) < 0.4).astype(int)
                if kind == "mixed": c = rng.choice([0, 0, 0, 1, -1], n)
                if kind == "tie": c = np.array([0, 0, *rng.choice([1, -1], n - 2)])
                if kind == "late": more["tl"] = np.round(x * rng.uniform(0, 0.5, n) * (rng.random(n) < 0.4), 2)
                if fixed is not None: more["fixed"] = fixed
                yield f"{name} {rate} {fixed} {kind} {n}", lambda f=getattr(s, name + "ServiceAgeing"), a=(x, services), m=dict(c=c, rate=rate, **more): f.fit(*a, **m)

def onesample(s, rng):
    for name in ("Weibull", "LogNormal", "LogLogistic", "Exponential", "Gamma", "Normal", "Gumbel", "Rayleigh", "Beta"):
        for kind in ("lfp", "lfp few", "lfp right window", "zi", "left window", "plain", "fixed", "one age"):
            n = int(rng.integers(2, 5)) if "few" in kind else int(rng.choice([8, 30, 100]))
            x = np.round(rng.beta(2, 3, n) if name == "Beta" else 10 * rng.weibull(1.7, n) + 0.05, 2) ; x = np.clip(x, 0.01, 0.99) if name == "Beta" else x
            c = (rng.random(n) < 0.4).astype(int); more = dict(c=c)
            if "lfp" in kind: more["lfp"] = True
            if "right window" in kind: more["tr"] = np.full(n, float(np.max(x)) * (1.0 if name == "Beta" else 1.3)); more["c"] = np.zeros(n, int)
            if kind == "zi": x = np.where(rng.random(n) < 0.2, 0.0, x); more = dict(zi=True, c=np.where(x == 0, 0, c))
            if kind == "left window": more["tl"] = x * 0.3
            if kind == "one age": x = np.full(n, 3.0 if name != "Beta" else 0.3); more = dict(c=rng.choice([1, -1], n))
            if kind == "fixed": d = getattr(s, name); more["fixed"] = {list(d.param_map)[0]: 5.0 if name != "Beta" else 2.0}
            yield f"{name} {kind} {n}", lambda f=getattr(s, name), a=(x,), m=more: f.fit(*a, **m)

def run(part, out, seed, reps):
    sys.path.insert(0, "."); import surpyval as s
    rows = []
    for rep in range(reps):
        rng = np.random.default_rng([20261226, 21, seed, rep])
        for name, fit in globals()[part](s, rng):
            t = time.perf_counter(); row = {"name": name, "rep": rep}
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                try:
                    m = fit(); row["params"] = np.asarray(m.params, float).tolist(); row["ll"] = -float(m._neg_ll if hasattr(m, "_neg_ll") else m.neg_ll()); row["maximum"] = m.maximum
                    row["gap"] = getattr(m, "maximum_gap", None); row["exists"] = getattr(m, "maximum_exists", None)
                except Exception as e: row["error"] = type(e).__name__; row["says"] = str(e)[:400]
            row["ms"] = 1000 * (time.perf_counter() - t); row["warned"] = [str(v.message)[:60] for v in w]; rows.append(row)
    json.dump({"file": s.__file__, "rows": rows}, open(out, "w"))

def compare(new, old):
    a, b = (json.load(open(f)) for f in (new, old)); print(a["file"], "|", b["file"], len(a["rows"]), "fits")
    from collections import Counter
    said = Counter(); slow = []
    for p, q in zip(a["rows"], b["rows"]):
        assert p["name"] == q["name"]; tag = f'{p["rep"]} {p["name"]}'
        if ("error" in p) != ("error" in q):
            said["refused now" if "error" in p else "fitted now"] += 1; one = p if "error" in p else q; other = q if "error" in p else p
            print("REFUSED NOW" if "error" in p else "FITTED NOW", tag, other["maximum"], np.round(other["params"], 4), round(other["ll"], 4), "|", one["error"], one["says"][:230])
        elif "error" in p: said["both refuse" + ("" if p["says"] == q["says"] else ", other words")] += 1
        else:
            d = p["ll"] - q["ll"]; moved = np.nanmax(np.abs(np.subtract(p["params"], q["params"])) / (1e-12 + np.abs(q["params"])))
            said["lower" if d < -1e-7 else "higher" if d > 1e-7 else "same" if moved == 0 else "moved, as high"] += 1; said[f'{q["maximum"]} -> {p["maximum"]}'] += 1
            if d < -1e-7 or (d <= 1e-7 and moved > 1e-3): print("WORSE" if d < -1e-7 else "MOVED", tag, d, moved, q["maximum"], "->", p["maximum"], q["params"], p["params"])
            if d > 1e-4: print("HIGHER", tag, round(d, 5), q["maximum"], "->", p["maximum"])
            if p["exists"] is False and p["maximum"] == "verified": print("CONTRADICTS", tag)
            if set(q["warned"]) != set(p["warned"]): said["warnings differ"] += 1; print("WARNS", tag, q["maximum"], q["warned"], "->", p["maximum"], p["warned"])
            slow.append((p["ms"] / q["ms"], p["ms"], q["ms"], tag))
    print(dict(said)); r = np.array([v[:3] for v in slow]); print("time: total %.1f s against %.1f s; ratio median %.2f, 90%% %.2f; slowest" % (r[:, 1].sum() / 1e3, r[:, 2].sum() / 1e3, np.median(r[:, 0]), np.quantile(r[:, 0], 0.9)), [(round(a, 1), round(b), round(c), t) for a, b, c, t in sorted(slow, reverse=True)[:4]])

if __name__ == "__main__":
    if sys.argv[1] == "run": run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    else: compare(*sys.argv[2:4])

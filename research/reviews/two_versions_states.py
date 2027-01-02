"""Causes with windows, visits and spells with unknown times: the same data
fitted in two checkouts. `run OUT GROUP SEED N [check]` in each; `compare NEW
OLD`. The seeds were fixed before any result was seen."""
import json, signal, sys, time, warnings
import numpy as np

ODD = ["plain"] * 6 + ["alike", "end", "one", "single", "tiny", "huge", "ties", "counts"]

def causes(rng):
    m = int(rng.choice([4, 8, 20, 60, 200])); k = int(rng.choice([1, 2, 2, 2, 3])); odd = str(rng.choice(ODD))
    T = rng.exponential(1 / rng.uniform(0.2, 1, k), (m, k)) ** (1 / rng.choice([0.7, 1, 2, 4])); t = T.min(1); way = T.argmin(1)
    step = float(rng.choice([0.25, 0.5, 1.0, 3.0])); end = float(np.ceil(np.quantile(t, rng.choice([0.5, 0.8, 1.0])) / step) * step)
    late = np.where(rng.random(m) < 0.3, rng.uniform(0, 0.5, m) * t, 0.0) if rng.random() < 0.3 else np.zeros(m)
    c = np.where(t >= end, 1, np.where(rng.random(m) < rng.choice([0, 0.3, 0.7]), 0, 2))
    lo = np.floor(t / step) * step; X = np.c_[lo, lo + step]; X[c == 0] = t[c == 0][:, None]; X[c == 1] = end
    if odd == "alike": X[:], c[:], late[:] = X[0], c[0], 0
    if odd == "end": c[:] = np.where(rng.random(m) < 0.3, 1, 2); X[:] = [end - step, end]; X[c == 1] = end; late[:] = 0
    if odd == "one": c[1:] = 1; X[1:] = end; late[:] = 0; c[0] = 2; X[0] = [max(0, end - step), end]
    if odd == "single": way[:] = np.minimum(way, k - 1); way[way == k - 1] = 0; way[0] = k - 1; c[0] = 2 if c[0] == 1 else c[0]; X[0] = X[0] if X[0, 0] < X[0, 1] or c[0] == 0 else [end - step, end]
    if odd == "ties": X = np.where((c == 0)[:, None], np.round(t)[:, None] + 1, X)
    c = np.where((c == 2) & (X[:, 0] <= late), -1, c)
    if rng.random() < 0.3: X[c == -1, 0] = X[c == -1, 1]
    c[(c == -1) & (X[:, 0] < X[:, 1])] = 2
    e = np.array(["a", "b", "d"], dtype=object)[way]; e[c == 1] = None
    if rng.random() < 0.25: e[(rng.random(m) < 0.2) & (c != 0)] = None
    n = rng.integers(1, 6, m) if odd == "counts" else np.ones(m, int)
    f = {"tiny": 1e-6, "huge": 1e6}.get(odd, 1.0)
    laws = [["Exponential"], ["Exponential"], ["Rayleigh"], ["Weibull"], ["Weibull"], ["LogNormal"], ["LogLogistic"], ["Weibull", "LogNormal", "Weibull"], ["Exponential", "Weibull", "Exponential"], ["Normal"], ["Gumbel"], ["Gamma"], ["Mine"]][rng.integers(13)]
    return dict(kind="causes", odd=odd, x=X * f, c=c, n=n, e=e, tl=late * f, laws=laws, Z=np.c_[rng.normal(size=m) * 10.0 ** rng.choice([0, 0, 3, -3]), rng.integers(0, 2, m)][:, : int(rng.integers(1, 3))] if rng.random() < 0.5 else None, fam=str(rng.choice(["PH", "AFT", "PO"])))

CHAINS = {"one": ("ab", ["ab"]), "back": ("ab", ["ab", "ba"]), "ways": ("abc", ["ab", "ac"]), "ill": ("abc", ["ab", "ac", "bc"]), "line": ("abc", ["ab", "bc"]), "illback": ("abc", ["ab", "ba", "ac", "bc"])}

def visits(rng):
    name = str(rng.choice(list(CHAINS))); states, moves = CHAINS[name]; odd = str(rng.choice(ODD)); units = int(rng.choice([3, 8, 20, 60])); K = len(states)
    Q = np.zeros((K, K))
    for a, b in moves: Q[states.index(a), states.index(b)] = rng.choice([0.05, 0.3, 1.0]) * rng.uniform(0.5, 2)
    equal = rng.random() < 0.4; x, s, i = [], [], []; many = int(rng.choice([1, 2, 4, 8])); shape = float(rng.choice([1, 1, 2]))
    if odd == "one": Q *= 1e-9
    for u in range(units):
        gaps = np.ones(many) if equal else np.round(rng.uniform(0.2, 2.5, many), 2); at = np.r_[0, np.cumsum(gaps)] + (rng.integers(0, 3) if rng.random() < 0.1 else 0); now = 0; t = at[0]; seen = [now]; nxt = np.inf
        def leave(t, now): return t + rng.exponential() ** (1 / shape) / Q[now].sum() if Q[now].sum() > 0 else np.inf
        nxt = leave(t, now)
        for v in at[1:]:
            while nxt <= v: now = int(rng.choice(K, p=Q[now] / Q[now].sum())); nxt = leave(nxt, now)
            seen.append(now)
        if odd == "alike" and u: at, seen = first
        if u == 0: first = (at, list(seen))
        x += list(at); s += [states[j] for j in seen]; i += [u] * len(at)
    x, s, i = np.array(x), np.array(s, dtype=object), np.array(i)
    last = np.r_[i[1:] != i[:-1], True]
    if odd == "one": s[-1] = moves[0][1]
    if odd == "end": s[:] = "a"; s[last] = np.where(rng.random(units) < 0.6, moves[0][1], "a")
    if odd == "single" and K > 2: s[s == states[1]] = "a"; s[len(s) - 1] = states[1]
    f = {"tiny": 1e-6, "huge": 1e6}.get(odd, 1.0)
    how = str(rng.choice(["panel", "panel", "panel", "cov", "hidden", "par", "par", "parcov"]))
    return dict(kind="visits", odd=odd, chain=name, how=how, x=x * f, s=s, i=i, moves=moves, Z=(rng.normal(size=units) if rng.random() < 0.5 else rng.integers(0, 2, units).astype(float))[i][:, None], law=str(rng.choice(["Exponential", "Weibull", "LogNormal", "Mine"])), clock=str(rng.choice(["forward", "forward", "reset"])))

def spells(rng):
    chain = str(rng.choice(["ways", "ill", "line", "illback"])); states, moves = CHAINS[chain]; odd = str(rng.choice(ODD)); units = int(rng.choice([4, 12, 40])); step = float(rng.choice([0.5, 1.5, 3])); rows = []; end = float(rng.choice([4, 12]))
    out = {a: [m[1] for m in moves if m[0] == a] for a in states}
    for u in range(units):
        t, now, since, clear = 0.0, "a", 0.0, 0.0
        for _ in range(12):
            if not out[now]: break
            t += rng.exponential(rng.choice([1.0, 2.0])); to = str(rng.choice(out[now]))
            if t > end or (odd == "one" and u): rows.append((end, end, None, now, since, u)); break
            low = np.floor(t / step) * step
            if odd == "end": low = end - step
            hit = (rng.random() < 0.6 and low >= clear) or (odd == "end" and now == "a")
            rows.append((low, low + step, to, now, since, u) if hit else (t, t, to, now, since, u))
            since, clear = 0.5 * (rows[-1][0] + rows[-1][1]), rows[-1][1]; t, now = clear, to
            if clear >= end: break
    if odd == "alike": mine = [r for r in rows if r[5] == 0]; rows = [(*r[:5], u) for u in range(units) for r in mine]
    lo, hi, e, st, tl, i = map(list, zip(*rows)); f = {"tiny": 1e-6, "huge": 1e6}.get(odd, 1.0)
    return dict(kind="spells", odd=odd, chain=chain, x=np.c_[lo, hi] * f, e=e, s=st, tl=np.array(tl) * f, i=i, moves=moves, law=str(rng.choice(["Exponential", "Exponential", "Weibull", "Mine"])), clock=str(rng.choice(["forward", "reset"])))

LONGEST = 40

class TooLong(BaseException): pass

def too_long(*_): raise TooLong(f"more than {LONGEST} s")

GROUPS = dict(causes=causes, visits=visits, spells=spells)

def mine(s):
    """A user's own law with the name of the Weibull: half of it, and half an
    Exponential of the mean 5."""
    import autograd.numpy as anp
    base = type(s.Weibull)
    class Own(base):
        __module__ = "users_own"
        def sf(self, x, *p): return 0.5 * anp.exp(-base.Hf(self, x, *p)) + 0.5 * anp.exp(-x / 5.0)
        def ff(self, x, *p): return 1.0 - self.sf(x, *p)
        def Hf(self, x, *p): return -anp.log(self.sf(x, *p))
        def df(self, x, *p): return 0.5 * base.df(self, x, *p) + 0.1 * anp.exp(-x / 5.0)
        def hf(self, x, *p): return self.df(x, *p) / self.sf(x, *p)
        def log_sf(self, x, *p): return anp.log(self.sf(x, *p))
        def log_ff(self, x, *p): return anp.log(self.ff(x, *p))
        def log_df(self, x, *p): return anp.log(self.df(x, *p))
    own = Own.__new__(Own); own.__dict__.update(s.Weibull.__dict__); return own

def fit(s, d, own):
    law = lambda name: own if name == "Mine" else getattr(s, name)
    if d["kind"] == "causes":
        labels = [k for k in "abd" if any(v == k for v in d["e"])]; exact = np.all((d["c"] == 0) | (d["c"] == 1)); kw = dict(c=d["c"], n=d["n"], tl=d["tl"])
        if d["Z"] is None: return s.ParametricCompetingRisks.fit(d["x"], d["e"], dist={k: law(d["laws"][j % len(d["laws"])]) for j, k in enumerate(labels)}, **kw)
        names = [n if n in ("Exponential", "Weibull", "Rayleigh", "LogNormal") else "Weibull" for n in d["laws"]]; fam = d["fam"]
        return s.ParametricCompetingRisksRegression.fit(d["x"], d["Z"], d["e"], model={k: getattr(s, names[j % len(names)] + fam) for j, k in enumerate(labels)}, **kw)
    moves = [tuple(m) for m in d["moves"]]
    if d["kind"] == "spells": return s.ParametricMultiState.fit(d["x"], d["e"], d["s"], d["tl"], d["i"], transitions=moves, dist=law(d["law"]), clock=d["clock"])
    a = (d["x"], d["s"], d["i"]); az = (d["x"], d["Z"], d["s"], d["i"])
    if d["how"] == "panel": return s.PanelMultiState.fit(*a, transitions=moves)
    if d["how"] == "cov": return s.PanelMultiStateRegression.fit(*az, transitions=moves)
    if d["how"] == "hidden": return s.PanelMultiState.fit(*a, transitions=moves, misclassification=[("a", "b"), ("b", "a")])
    if d["how"] == "par": return s.ParametricPanelMultiState.fit(*a, transitions=moves, dist=law(d["law"]), clock=d["clock"])
    return s.ParametricPanelMultiStateRegression.fit(*az, transitions=moves, model=s.WeibullPH if d["law"] == "Weibull" else s.ExponentialPH, clock=d["clock"])

def numbers(m):
    out = []
    if hasattr(m, "models"):
        for v in m.models.values(): out += np.ravel(np.asarray(v.params, float)).tolist()
    elif hasattr(m, "params"): out = np.ravel(np.asarray(m.params, float)).tolist()
    return out

def run(out, group, seed, n, check):
    sys.path.insert(0, "."); import surpyval as s
    own = mine(s); rows = []; rng = np.random.default_rng([20261226, 18, seed, list(GROUPS).index(group)])
    for i in range(n):
        d = GROUPS[group](rng); what = " ".join(str(d.get(k)) for k in ("odd", "chain", "how", "laws", "law", "clock", "fam")) + (" Z" if d.get("Z") is not None else "") + f" m={len(d['x'])}"
        row = dict(i=i, what=what)
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always"); t = time.perf_counter()
            signal.signal(signal.SIGALRM, too_long); signal.alarm(LONGEST)
            try: m = fit(s, d, own)
            except (Exception, TooLong) as e: row["error"] = f"{type(e).__name__}: {e}"[:400]
            signal.alarm(0); row["ms"] = 1e3 * (time.perf_counter() - t)
        row["said"] = [f"{v.category.__name__}: {v.message}"[:220] for v in w]
        if "error" not in row:
            try:
                row.update(ll=-float(m.neg_ll()), maximum=m.maximum, params=numbers(m), gap=getattr(m, "maximum_gap", None)); json.dumps(row)
                if check: 
                    row["exists"] = m.maximum_exists; t = time.perf_counter(); before = numbers(m); a = m.maximum_check(); row.update(status=a.status, why=str(a)[:200], check_gap=a.gap, check_ms=1e3 * (time.perf_counter() - t)); assert before == numbers(m)
            except Exception as e: row["after"] = f"{type(e).__name__}: {e}"[:300]
        rows.append(row); json.dump(dict(file=s.__file__, rows=rows), open(out, "w"), default=str)

def compare(new, old):
    from collections import Counter
    a, b = (json.load(open(f)) for f in (new, old)); n = Counter(); print(a["file"], b["file"], len(a["rows"]), len(b["rows"]))
    for p, q in zip(a["rows"], b["rows"]):
        assert p["what"] == q["what"]
        for r, who in ((p, "NEW"), (q, "OLD")):
            if "after" in r: print("AFTER", who, p["i"], p["what"], r["after"])
        if "TooLong" in p.get("error", "") + q.get("error", ""): n[f'too long: new {"TooLong" in p.get("error", "")}, old {"TooLong" in q.get("error", "")}'] += 1; print("LONG", p["i"], p["what"], p["ms"], q["ms"], p.get("ll"), q.get("ll")); continue
        if "error" in p or "error" in q:
            n["both refused" if "error" in p and "error" in q else "refused now" if "error" in p else "fitted now"] += 1
            if "error" not in q or ("error" in p and p["error"] != q["error"]) : print("REFUSED" if "error" not in q else "WORDS", p["i"], p["what"], "|", p["error"], "| was", q.get("maximum", q.get("error")), q.get("ll"))
            elif "error" not in p: print("FITTED", p["i"], p["what"], p["maximum"], p.get("exists"), p.get("ll"), "| was", q["error"][:130])
            continue
        if "ll" not in p or "ll" not in q: continue
        dif = p["ll"] - q["ll"]; tol = 1e-6 * max(1, abs(q["ll"]) * 1e-2)
        word = "LOWER" if not dif >= -tol else "higher" if dif > tol else "same"; n[word] += 1; n[f'{q["maximum"]} -> {p["maximum"]}'] += 1
        if word == "same" and len(p["params"]) == len(q["params"]) and not np.allclose(p["params"], q["params"], rtol=1e-3, atol=1e-6): n["same height, other parameters"] += 1; print("MOVED", p["i"], p["what"], np.round(p["params"], 5).tolist(), np.round(q["params"], 5).tolist(), p["maximum"], q["maximum"])
        if word != "same": print(word, p["i"], p["what"], "%.4g" % dif, p["maximum"], q["maximum"], np.round(p["params"], 4).tolist()[:6], np.round(q["params"], 4).tolist()[:6])
        fresh = [v for v in p["said"] if v[:60] not in {u[:60] for u in q["said"]}]; gone = [v for v in q["said"] if v[:60] not in {u[:60] for u in p["said"]}]
        if fresh or gone: print("SAID", p["i"], p["what"], "+", [v[:130] for v in fresh], "-", [v[:130] for v in gone])
        if p.get("exists") is False and p["maximum"] not in ("no finite maximum",): print("NONE?", p["i"], p["what"], p["maximum"], p["why"])
    for r in a["rows"]:
        if "status" in r: n["check: " + r["status"]] += 1; n["exists: " + str(r["exists"])] += 1
        if r.get("check_ms", 0) > 2e4 or r["ms"] > 2e4: print("SLOW", r["i"], r["what"], r["ms"], r.get("check_ms"))
    t = np.array([(p["ms"], q["ms"]) for p, q in zip(a["rows"], b["rows"])]); print(dict(n)); print("ms", t.sum(0).round(), "median", np.median(t, 0).round(1), "ratio", np.median(t[:, 0] / t[:, 1]).round(2), "most", (t[:, 0] / t[:, 1]).max().round(1))

if __name__ == "__main__": run(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]), len(sys.argv) > 6) if sys.argv[1] == "run" else compare(*sys.argv[2:4])

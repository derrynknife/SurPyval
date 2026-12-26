"""Claims against searches of their own, written out here: a "verified" fit
that something beats, a refusal of data that have a best answer, a
maximum_exists of the wrong sign. Causes with windows (any two-parameter law) and visits
under constant intensities. `cd CHECKOUT; python claims_states.py SEED SECONDS`."""
import sys, time, warnings
from collections import Counter
sys.path.insert(0, "."); import numpy as np, surpyval as s
from scipy.linalg import expm
from scipy.optimize import minimize
from surpyval.utils.no_maximum import NoFiniteMaximumError
warnings.simplefilter("ignore")
CHAINS = {"one": ("ab", ["ab"]), "back": ("ab", ["ab", "ba"]), "ways": ("abc", ["ab", "ac"]), "ill": ("abc", ["ab", "ac", "bc"]), "line": ("abc", ["ab", "bc"]), "illback": ("abc", ["ab", "ba", "ac", "bc"])}

def search(fun, starts, limit):
    """The lowest of fun, in logs, and whether it is well inside."""
    best = None
    for u in starts:
        r = minimize(fun, u, method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-7, fatol=1e-11))
        r = min((minimize(fun, r.x, method="L-BFGS-B"), r), key=lambda v: v.fun)
        if best is None or r.fun < best.fun: best = r
    return best, bool(np.max(np.abs(best.x)) < limit)

def visits(rng):
    name = str(rng.choice(list(CHAINS))); states, moves = CHAINS[name]; K = len(states); units = int(rng.choice([2, 3, 5, 10])); at = [(states.index(a), states.index(b)) for a, b in moves]; Q0 = np.zeros((K, K))
    for a, b in at: Q0[a, b] = rng.choice([0.1, 0.6, 2.0])
    x, st, i = [], [], []; equal = rng.random() < 0.3
    for u in range(units):
        g = np.ones(2) if equal else np.round(rng.exponential(1, int(rng.integers(1, 4))) + 0.05, 2); now = int(rng.integers(0, 2)) if rng.random() < 0.3 else 0; t = np.r_[0, np.cumsum(g)]; seen = [now]
        for d in g: P = expm((Q0 - np.diag(Q0.sum(1))) * d); now = int(rng.choice(K, p=np.clip(P[now], 0, None) / np.clip(P[now], 0, None).sum())); seen.append(now)
        x += t.tolist(); st += seen; i += [u] * len(t)
    x, st, i = np.array(x), np.array(st), np.array(i); k = np.flatnonzero(i[1:] == i[:-1]) + 1; cells, n = np.unique(np.c_[np.round(x[k] - x[k - 1], 6), st[k - 1], st[k]], axis=0, return_counts=True)
    def fun(u):
        Q = np.zeros((K, K)); 
        for (a, b), v in zip(at, np.exp(np.clip(u, -30, 12))): Q[a, b] = v
        Q -= np.diag(Q.sum(1)); out = 0.0
        for (d, a, b), m in zip(cells, n): out -= m * np.log(max(expm(Q * d)[int(a), int(b)], 1e-300))
        return out
    fit = lambda: s.PanelMultiState.fit(x, np.array(list(states), object)[st], i, transitions=[tuple(m) for m in moves])
    return f"{name} {'equal' if equal else ''}", fit, fun, [np.full(len(at), v) + rng.normal(0, 0.7, len(at)) for v in (-2.0, 0.5, 2.5)], 9.0, (x.tolist(), st.tolist(), i.tolist())

def causes(rng):
    name = str(rng.choice(["Exponential", "Weibull", "LogNormal", "LogLogistic"])); dist = getattr(s, name); K = int(rng.choice([1, 2, 2])); m = int(rng.choice([2, 3, 4, 6, 12])); ages = np.sort(rng.choice(np.arange(1, 9), 3, replace=False)).astype(float); edges = np.r_[0, ages]
    X, c, e = [], [], []
    for _ in range(m):
        j = int(rng.integers(0, 4)); r = rng.random()
        if r < 0.6 and j < 3: X.append((edges[j], edges[j + 1])); c.append(2); e.append("ab"[rng.integers(K)])
        elif r < 0.7: v = float(rng.choice(ages)); X.append((v, v)); c.append(0); e.append("ab"[rng.integers(K)])
        else: v = float(edges[max(j, 1)]); X.append((v, v)); c.append(1); e.append(None)
    X, c = np.array(X), np.array(c); labels = [k for k in "ab" if k in e]
    if not labels: return causes(rng)
    size = 1 if name == "Exponential" else 2; nodes, weight = np.polynomial.legendre.leggauss(60); positive = [b[0] == 0 for b in dist.bounds]
    def fun(u):
        p = [np.where(positive, np.exp(np.clip(v, -25, 25)), v) for v in np.reshape(u, (len(labels), size))]; out = 0.0
        with np.errstate(all="ignore"):
            for (a, b), f, k in zip(X, c, e):
                if f == 1: out -= sum(float(dist.log_sf(a, *q)) for q in p); continue
                at = np.array([a]) if f == 0 else 0.5 * (a + b) + 0.5 * (b - a) * nodes; chance = np.exp(dist.log_df(at, *p[labels.index(k)]) + sum(dist.log_sf(at, *q) for j, q in enumerate(p) if labels[j] != k))
                chance = float(chance[0]) if f == 0 else 0.5 * (b - a) * float(weight @ chance)
                if len(labels) == 1 and f == 2: chance = float(dist.sf(a, *p[0]) - dist.sf(b, *p[0]))
                out -= np.log(chance) if chance > 0 else -700.0
        return out if np.isfinite(out) else 1e5
    starts = [np.tile([np.log(v)] + ([w] if size == 2 else []), len(labels)) + rng.normal(0, 0.2, size * len(labels)) if name != "LogNormal" else np.tile([np.log(v), -w], len(labels)) + rng.normal(0, 0.2, 2 * len(labels)) for v, w in ((3.0, 0.5), (6.0, 0.0), (4.0, 1.5))]
    if name == "Exponential": starts = [-u for u in starts]
    return f"{name} K={len(labels)}", lambda: s.ParametricCompetingRisks.fit(X, e, c=c, dist=dist), fun, starts, 4.0, (X.tolist(), c.tolist(), e)

def main(seed, seconds):
    rng = np.random.default_rng([20261226, 180, seed]); n = Counter(); end = time.time() + seconds
    while time.time() < end:
        kind = visits if rng.random() < 0.5 else causes; what, fit, fun, starts, limit, data = kind(rng); tag = kind.__name__; n[tag] += 1; exists = None
        try: m = fit(); state, exists, ll = m.maximum, getattr(m, "maximum_exists", None), -float(m.neg_ll())
        except NoFiniteMaximumError as err: state, said = "refused", str(err)[:90]
        except Exception as err: n[f"{tag} {type(err).__name__}"] += 1; continue
        check = m.maximum_check() if state != "refused" and hasattr(m, "maximum_check") else None
        if check is not None and check.status == "proven": state = "verified"
        n[f"{tag} {state}, exists {exists}"] += 1
        best, inside = search(fun, starts, limit)
        if state == "refused":
            H = np.array([[fun(best.x + 1e-3 * (a + b)) - fun(best.x + 1e-3 * (a - b)) - fun(best.x - 1e-3 * (a - b)) + fun(best.x - 1e-3 * (a + b)) for a in np.eye(best.x.size)] for b in np.eye(best.x.size)]) / 4e-6
            if inside and np.linalg.eigvalsh(H)[0] > 1e-2: n[f"{tag} refused, with a peak"] += 1; print("PEAK", tag, what, best.x.round(3), -best.fun, said, data)
            continue
        if -best.fun > ll + 1e-5:
            n[f"{tag} {state}: beaten"] += 1
            if state == "verified" or (inside and -best.fun > ll + 1e-2): print("BEATEN", tag, what, state, "by %.3g" % (-best.fun - ll), "inside", inside, best.x.round(3), data)
        if exists and not inside: n[f"{tag} exists, search far out"] += 1
        if exists and not inside and -best.fun > ll + 1e-5: print("FAR", tag, what, state, best.x.round(2), -best.fun, ll, data)
        if state in ("no finite maximum", "unverified"): n[f"{tag} {state}, inside {inside}"] += 1
    print(s.__file__, seed, dict(n))

if __name__ == "__main__": main(int(sys.argv[1]), float(sys.argv[2]))

"""Small samples of equivalent ages and of service ageing with p held, where a
limit can do better than any answer: is each "local maximum" a peak, and is any
refusal of data that have one? `cd CHECKOUT; python peak_short_of_limit.py SEED SECONDS`.
The seeds were fixed before any result was seen."""
import sys, time, warnings
from collections import Counter
sys.path.insert(0, "."); import numpy as np, surpyval as s; from surpyval.utils.no_maximum import NoFiniteMaximumError
warnings.simplefilter("ignore")
FAMILIES = ("Weibull", "LogNormal", "LogLogistic", "Gamma", "Exponential"); GRID = np.geomspace(1e-5, 1e7, 73)

def profile(at):
    def of(v):
        try: return at(v)
        except Exception: return -np.inf
    return of

def equivalence(rng):
    name = str(rng.choice(FAMILIES)); n = int(rng.integers(3, 13)); unit = 10.0 ** rng.choice([0, 0, 0, -6, 6])
    b = rng.weibull(rng.choice([1, 3]), n) * 5 + 0.5; a = rng.lognormal(0, rng.choice([0.2, 1, 2]), n) * rng.choice([0.05, 1])
    if rng.random() < 0.3: a[rng.integers(n)] *= 100
    if rng.random() < 0.2: b[rng.integers(n)] *= 30
    c = (rng.random(n) < rng.choice([0, 0.3])).astype(int); c[:2] = 0; a, b = np.round(a, 3) + 0.001, np.round(b, 3); a, b = a * unit, b * unit * float(rng.choice([1, 1, 1e-3]))
    dist = getattr(s, name)
    def at(k): g = a + k * b; return -float(dist.fit(g, c=c).neg_ll()) + np.log(g[c == 0]).sum()
    return f"{name} n={n} unit={unit:g}", lambda: getattr(s, name + "Equivalence").fit(a, b, c=c), profile(at), lambda m: float(m.params[-1]), np.median(a) / np.median(b), (a, b, c)

def outlying(rng):
    """The first clock says little but for one unit, where a limit that does
    better can have a peak beside it."""
    name = str(rng.choice(["LogLogistic", "LogLogistic", "LogNormal", "Weibull", "Gamma"])); n = int(rng.integers(5, 14)); a = rng.lognormal(0, rng.choice([0.2, 0.4]), n); b = rng.lognormal(0, 0.3, n)
    a[rng.integers(n)] *= 10.0 ** rng.uniform(0.5, 2.5); b[rng.integers(n)] *= 10.0 ** rng.uniform(0, 1.8); a, b, c = np.round(a, 2), np.round(b, 2), np.zeros(n, int); dist = getattr(s, name)
    def at(k): g = a + k * b; return -float(dist.fit(g).neg_ll()) + np.log(g).sum()
    return f"{name} outlying n={n}", lambda: getattr(s, name + "Equivalence").fit(a, b), profile(at), lambda m: float(m.params[-1]), 1.0, (a.tolist(), b.tolist())

def service(rng):
    name = str(rng.choice(FAMILIES)); n = int(rng.integers(2, 10)); p = float(rng.choice([0.5, 1, 2, 3])); unit = 10.0 ** rng.choice([0, 0, 0, -6, 6])
    x = np.round(rng.weibull(2.5, n) * 8 + 0.5, 1); services = [np.round(np.sort(rng.uniform(0.1, v, rng.integers(0, 3))), 1) for v in x]; services = [np.unique(v[(v > 0) & (v < w)]) * unit for v, w in zip(services, x)]
    c = (rng.random(n) < rng.choice([0, 0.3])).astype(int); c[:2] = 0; x = x * unit; f = getattr(s, name + "ServiceAgeing")
    return f"{name} p={p:g} n={n} unit={unit:g}", lambda: f.fit(x, services, c=c, rate="power", fixed={"p": p}), profile(lambda t: -float(f.fit(x, services, c=c, rate="power", fixed={"p": p, "theta": t}).neg_ll())), lambda m: float(m.params[list(m.parameter_names).index("theta")]), 5 * unit, (x.tolist(), [v.tolist() for v in services], c.tolist())

def main(seed, seconds):
    rng = np.random.default_rng([20261226, 17, seed]); n = Counter(); end = time.time() + seconds
    while time.time() < end:
        kind = [equivalence, service, outlying][int(rng.choice(3, p=[0.1, 0.4, 0.5]))]; what, fit, at, number, size, data = kind(rng); tag = kind.__name__; n[tag] += 1
        try: m = fit(); state = m.maximum
        except NoFiniteMaximumError as e: state = "refused"; said = str(e)
        except Exception as e: n[f"{tag} {type(e).__name__}"] += 1; print("ERROR", tag, what, str(e)[:120]); continue
        n[f"{tag} {state}"] += 1
        if state not in ("refused", "local maximum"): continue
        values = np.array([at(v * size) for v in GRID]); peaks = [] if state == "refused" and "no upper limit" in said else [k for k in range(1, 72) if values[k] > max(values[k - 1], values[k + 1]) + 1e-6]
        if state == "refused":
            if peaks and np.all(np.isfinite(values[peaks[0] - 1 : peaks[0] + 2])): n[f"{tag} refused, with a peak"] += 1; print("PEAK", tag, what, GRID[peaks] * size, values[peaks], data, said[:60])
            continue
        v = number(m); at_v = own = at(v); near = [at(v * by) for by in (0.7, 0.9, 1.1, 1.4)] if v > 0 else [at(size * by) for by in (1e-4, 1e-3)]
        good = (at_v > max(near[1], near[2]) and max(near[1:3]) > min(near[0], near[3]) if v > 0 else own >= max(near) - 1e-6)
        top = np.nanmax(values); n[f"{tag} local: a peak {bool(good)}, higher elsewhere {bool(top > own + 1e-6)}, highest peak {not any(values[k] > own + 1e-5 for k in peaks)}"] += 1
        if not good or not top > own + 1e-6 or any(values[k] > own + 1e-5 for k in peaks): print("LOOK", tag, what, "at", v, "own", own, "again", at_v, "near", near, "top", top, "peaks", [(GRID[k] * size, values[k]) for k in peaks], data)
    print(s.__file__, seed, dict(n))

if __name__ == "__main__": main(int(sys.argv[1]), float(sys.argv[2]))

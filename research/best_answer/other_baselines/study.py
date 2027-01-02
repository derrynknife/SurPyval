"""Fits through the package, then the cover: how many are proven, how many had
a higher point elsewhere, and what it costs."""
import sys, time, warnings, collections
import numpy as np
import surpyval as s
from surpyval.univariate.regression._covered import cover_proof
from surpyval.utils.no_maximum import NoFiniteMaximumError
warnings.simplefilter("ignore")
B = dict(LogNormalPH=s.LogNormalPH, NormalPH=s.NormalPH, LogisticPH=s.LogisticPH, LogLogisticPH=s.PH(s.LogLogistic), GumbelLEVPH=s.PH(s.GumbelLEV),
 WeibullPO=s.WeibullPO, LogNormalPO=s.LogNormalPO, NormalPO=s.NormalPO, GumbelPO=s.GumbelPO, GumbelLEVPO=s.PO(s.GumbelLEV), ExponentialPO=s.ExponentialPO, RayleighPO=s.PO(s.Rayleigh))
NAMES = list(B)
def draw(rng, how):
    n = {"tiny": int(rng.integers(5, 10)), "small": 25, "mid": 80, "far": 12, "groups": 40}[how]
    if how == "far": Z = rng.integers(30, 32, n)[:, None].astype(float)
    elif how == "groups": Z = np.eye(3)[rng.integers(0, 3, n)][:, 1:]
    else:
        Z = np.c_[rng.integers(0, 2, n), rng.normal(size=n).round(1)][:, :1+(how != "tiny")*int(rng.integers(0, 2))]
        if how == "mid": Z = Z[:, ::-1]
    x = np.ceil(20*rng.weibull(rng.choice([1., 2., 4.]), n)*np.exp(.4*(Z[:, 0]-Z[:, 0].mean()))+.01)
    c = rng.choice([0, 1, -1], n, p=[.7, .25, .05]) if how != "far" else rng.choice([0, 1], n, p=[.8, .2])
    return x, Z, c
if __name__ == "__main__":
    if len(sys.argv) > 4: B = {k: B[k] for k in sys.argv[4].split(",")}
    seed, reps = int(sys.argv[1]), int(sys.argv[2]); hows = sys.argv[3].split(",")
    for name, f in B.items():
        for how in hows:
            rng = np.random.default_rng([seed, NAMES.index(name), len(how)])
            out = collections.Counter(); T = []; F = []; gains = []
            for _ in range(reps):
                x, Z, c = draw(rng, how)
                a = time.perf_counter()
                try: m = f.fit(x, Z, c=c)
                except (NoFiniteMaximumError, ValueError) as e: out["refused"] += 1; continue
                b = time.perf_counter()
                p = cover_proof(f._penalised_kind if hasattr(f, "_penalised_kind") else None, m.distribution, m.data, m.params, log_likelihood=-m.neg_ll())
                d = time.perf_counter(); F.append(b-a); T.append(d-b)
                if p is None: out[m.maximum+": n/a"] += 1; continue
                if p.higher is not None:
                    gains.append(m.neg_ll()-m.model.neg_ll(m.data, *p.higher))
                out[m.maximum[:10]+": "+("proven" if p.gap is not None else "higher" if p.higher is not None else p.why)] += 1
            print(name, how, dict(out), "fit %.0f ms, proof %.0f (worst %.0f)" % tuple(1e3*np.array([np.median(F), np.median(T), np.max(T)])) if F else "", "gains", np.round(gains, 4)[:6] if gains else "", flush=True)

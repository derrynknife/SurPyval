"""Fits with one number of the law free (Exponential, Rayleigh, or a parameter held) and a share, zeros or both: "verified" against a dense search.

Two numbers only, so the search is a grid of 801 x 201 (share next to 0 and 1 too), refined twice about its best 6 points. "ABOVE" is a contradiction.
Seeds 9000 on, by turns over the families."""
import collections, sys, warnings
import numpy as np
import surpyval as sp
import own
warnings.simplefilter("ignore")
FAM = [("Exponential", "smallest"), ("Rayleigh", "smallest"), ("Weibull", "smallest"), ("LogNormal", "normal"), ("LogLogistic", "logistic"), ("Normal", "normal"), ("Gumbel", "smallest"), ("GumbelLEV", "largest"), ("Logistic", "logistic")]
def main(first, count):
    tally = collections.Counter(); worst = np.inf; left = []
    for seed in range(first, first + count):
        rng = np.random.default_rng(seed); name, law = FAM[seed % 9]; pos = seed % 9 < 5; mode = ("lfp", "zi", "both")[seed // 9 % 3] if pos else "lfp"
        rows = own.draw(rng, zeros=mode != "lfp", kinds=("exact", "run", "int") if mode == "both" else ("exact", "run", "by", "int")); f = np.exp if pos else (lambda v: v)
        x = [[0, 0] if k == "zero" else [f(y), f(y2 if k == "int" else y)] for k, y, y2, n in rows]; c = [{"run": 1, "by": -1, "int": 2}.get(r[0], 0) for r in rows]; n = [r[3] for r in rows]; d = getattr(sp, name)
        which = int(rng.integers(2)); u = np.concatenate([np.linspace(-9, 9, 801)])
        if name in ("Exponential", "Rayleigh"): fixed = None; line = lambda u, k=1. if name == "Exponential" else 2.: (u, k + 0 * u)
        elif which: b0 = np.exp(rng.normal(.3, .6)); fixed = {d.parameter_names[1]: b0 if name in ("Weibull", "LogLogistic") else 1 / b0}; line = lambda u: (u * b0, b0 + 0 * u)
        else: m0 = rng.uniform(-1, 1); fixed = {d.parameter_names[0]: np.exp(m0) if name in ("Weibull", "LogLogistic") else m0}; line = lambda u: (-m0 * np.exp(u), np.exp(u))
        try: m = d.fit(np.array(x), c=c, n=n, lfp=mode != "zi", zi=mode != "lfp", fixed=fixed)
        except ValueError as e: tally["refused"] += 1; continue
        tally[m.maximum] += 1
        if m.maximum != "verified": left.append((seed, name, mode, list(fixed or {}), m.maximum)); continue
        p = m.params; a, b = (np.log(p[0]), 1.) if name == "Exponential" else (-np.log(2 * p[0] ** 2), 2.) if name == "Rayleigh" else (-p[1] * np.log(p[0]), p[1]) if name in ("Weibull", "LogLogistic") else (-p[0] / p[1], 1 / p[1])
        zeros = mode == "zi"; use = rows if mode != "both" else [r for r in rows if r[0] != "zero"]
        at = float(own.exactly(law, use, a, b, {"lfp": m.lfp_p, "zi": 1 - m.f0, "both": (m.lfp_p - m.f0) / (1 - m.f0)}[mode], zeros))
        with np.errstate(all="ignore"):
            s = 1 / (1 + np.exp(-np.linspace(-9, 12, 201))); s[-1] = 1.; U, S = np.meshgrid(u, s, indexing="ij"); hu, hs = u[1] - u[0], 21 / 200
            def L(U, S): v = own.value(law, use, *line(U), S, zeros); return np.where(np.isfinite(v), v, -np.inf)
            V = L(U, S); best, bu, bs = V.max(), None, None
            for i in np.argsort(-V.ravel())[:6]:
                u0, l0, hu1, hs1 = U.ravel()[i], np.log(S.ravel()[i]) - np.log1p(-min(S.ravel()[i], 1 - 1e-6)), hu, hs
                for _ in range(8):
                    uu, ll = np.meshgrid(u0 + hu1 * np.linspace(-1, 1, 21), l0 + hs1 * np.linspace(-1, 1, 21), indexing="ij"); w = L(uu, 1 / (1 + np.exp(-ll))); k = w.argmax(); u0, l0 = uu.ravel()[k], ll.ravel()[k]; hu1 /= 5; hs1 /= 5
                    if w.max() > best: best, bu, bs = w.max(), u0, 1 / (1 + np.exp(-l0))
        over = m.maximum_gap - (best - at); worst = min(worst, over)
        if over < -1e-10: print("ABOVE", seed, name, mode, fixed, best - at, m.maximum_gap)
    print("seeds %d to %d:" % (first, first + count - 1), dict(tally), "least margin %.2g" % worst, left[:12])
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]))

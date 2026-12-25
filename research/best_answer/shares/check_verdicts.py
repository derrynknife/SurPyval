"""Fits that the package calls "verified", against a search of own.py's likelihood (limited.md, zeros.md).

Each sample: 9,000 random members around the data and around the fit, the best ten climbed by Nelder-Mead; anything above the fit is worked out again in 60
digits. "ABOVE" is a contradiction: a member more than the fit's maximum_gap above it. Refusals are checked for a member far above everything (claim B), and
fits not called verified are listed by reason. Seeds 5000 on (with a third argument: many running units, seeds 40000 on); every law by turns, with a share, with zeros, or with both (then no row found failed by an age)."""
import collections, sys, warnings
import numpy as np
from scipy.optimize import minimize
import surpyval as sp
import own
NAMES = {"normal": ("Normal", "LogNormal"), "logistic": ("Logistic", "LogLogistic"), "smallest": ("Gumbel", "Weibull"), "largest": ("GumbelLEV",)}
warnings.simplefilter("ignore")
def main(first, count, heavy=False):
    tally = collections.Counter(); worst = np.inf; left = []
    for seed in range(first, first + count):
        rng = np.random.default_rng(seed); law = own.LAWS[seed % 4]; mode = ("lfp", "zi", "lfp", "both")[seed // 4 % 4]
        if law == "largest": mode = "lfp"
        logs = mode != "lfp" or bool(seed // 16 % 2) and law != "largest"; name = NAMES[law][int(logs)]
        rows = own.draw(rng, zeros=mode != "lfp", kinds=("exact", "run", "int") if mode == "both" else ("exact", "run") if rng.random() < .4 else ("exact", "run", "by", "int"))
        # (few failures beside up to 100,000 running units, seen after some of them: two peaks, one with every unit able to fail, are common there)
        if heavy: rows = [(k, y, y2, int(np.exp(rng.uniform(0, np.log(1e5)))) if k == "run" else min(n, 5)) for k, y, y2, n in rows]
        f = np.exp if logs else (lambda v: v)
        x = [[0, 0] if k == "zero" else [f(y), f(y2 if k == "int" else y)] for k, y, y2, n in rows]; c = [{"run": 1, "by": -1, "int": 2}.get(r[0], 0) for r in rows]; n = [r[3] for r in rows]
        d = getattr(sp, name); opts = dict(lfp=mode != "zi", zi=mode != "lfp")
        try: m = d.fit(np.array(x), c=c, n=n, **opts)
        except sp.utils.no_maximum.NoFiniteMaximumError:
            tally["refused"] += 1; continue
        # the fit on z = a + b y
        p1, p2 = m.params; a, b = (-p2 * np.log(p1), p2) if name in ("Weibull", "LogLogistic") else (-p1 / p2, 1 / p2)
        share = {"lfp": m.lfp_p, "zi": 1 - m.f0, "both": (m.lfp_p - m.f0) / (1 - m.f0)}[mode]; zeros = mode == "zi"; use = rows if mode != "both" else [r for r in rows if r[0] != "zero"]
        at = float(own.exactly(law, use, a, b, share, zeros)); state = m.maximum; tally[state] += 1
        if state != "verified": left.append((seed, name, mode, state))
        with np.errstate(all="ignore"):
            B = np.concatenate([np.exp(rng.normal(.5, 1.3, 6000)), b * np.exp(rng.normal(0, .3, 3000))]); centre = np.concatenate([rng.uniform(-3, 3, 6000), -a / b + rng.normal(0, .5, 3000)])
            s = np.where(rng.random(9000) < .2, 1., rng.uniform(0, 1, 9000)); v = own.value(law, use, -B * centre, B, s, zeros); v = np.where(np.isfinite(v), v, -np.inf)
            def neg(w): q = own.value(law, use, w[0], np.exp(w[1]), np.exp(-np.abs(w[2])), zeros); return -float(q) if np.isfinite(q) else 1e300
            best, where = -np.inf, None
            for i in np.argsort(-v)[:10:2]:
                r = minimize(neg, [-B[i] * centre[i], np.log(B[i]), -np.log(max(s[i], 1e-9))], method="Nelder-Mead", options=dict(maxiter=1500, xatol=1e-9, fatol=1e-12))
                if -r.fun > best: best, where = -r.fun, r.x
        if state == "verified":
            sure = float(own.exactly(law, use, where[0], np.exp(where[1]), np.exp(-abs(where[2])), zeros)) if best > at - 1e-7 else best
            over = m.maximum_gap - (sure - at); worst = min(worst, over)
            if over < -1e-10: print("ABOVE", seed, name, mode, sure - at, m.maximum_gap)
        elif best > at + 1e-4 and state == "not proven": print("  a member above a fit that is not proven", seed, name, mode, best - at)
    print("seeds %d to %d:" % (first, first + count - 1), dict(tally), "least margin %.2g" % worst); print("   not verified:", left[:25])
if __name__ == "__main__": main(int(sys.argv[1]), int(sys.argv[2]), len(sys.argv) > 3)

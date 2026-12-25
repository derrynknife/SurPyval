"""Step 1: the joint search of a zero-inflated regression on data whose rows
all say whether the unit was a zero, against the two parts searched alone.
Usage: check_zi.py SEED COUNT (the runs of notes.md: seeds 100 to 103, 12)."""
import sys
import numpy as np
from own import LAWS, loglik, sample, search

seed, count = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
worst, done = 0.0, 0
for k in range(count):
    law = LAWS[k % 5]
    while True:
        d = sample(rng, "zi", law, 14, late=0.3 * (k % 2))
        zero = d["x"] == 0
        ok = all(0 < zero[d["g"] == g].sum() < (d["g"] == g).sum()
                 and len(set(d["x"][(d["g"] == g) & (d["kind"] == "o")
                                    & ~zero])) > 1 for g in (0, 1))
        if ok:
            break
    joint = search(d, seed=k, count=8)[0]
    # the parts: a share by group in closed form (late rows say nothing),
    # and the life with the share held at one half
    share = 0.0
    for g in (0, 1):
        at = (d["g"] == g) & (d["tl"] == 0)
        r, m = (zero & at).sum(), at.sum()
        share += r * np.log(r / m) + (m - r) * np.log(1 - r / m)
    rest = {q: (v[~zero] if isinstance(v, np.ndarray) else v)
            for q, v in d.items()}
    rest["Zs"] = rest["Zs"][:, :0]
    base = (rest["tl"] == 0).sum() * np.log(.5)
    held = rest | {"model": "mix"}   # a share of 1 is the plain life
    q = joint[1]
    from scipy import optimize
    f = lambda v: -loglik(held, np.r_[40.0, v])
    best = min(optimize.minimize(f, q[2:] * w, method="Nelder-Mead",
               options=dict(maxiter=4000, xatol=1e-10, fatol=1e-12)).fun
               for w in (1.0, 0.8))
    gap = joint[0] - (share - best)
    worst, done = max(worst, abs(gap)), done + 1
    if abs(gap) > 1e-6:
        print("DIFFERS", seed, k, law, gap)
print("seed", seed, "samples", done, "largest difference", worst)

"""2.3: is there a maximum? The rule against a search from many starts.
Usage: check_short.py MODEL LAW SEED COUNT."""
import sys
import numpy as np
from own import sample, search, loglik, split
from rules import one_age, separated, short_ptc, too_short_mix

model, law, seed, count = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:5])
rng = np.random.default_rng(seed)
tally, worst = {}, 0.0
for k in range(count):
    while True:
        life = model == "mix" and k % 2 == 1
        d = sample(rng, model, law, 12, on_life=life,
                   continuous=model == "ptc" and k % 2 == 1)
        e = d["kind"] == "o"
        if d["Zs"][:, 0].std() == 0:
            continue
        if model == "ptc" and k % 2 == 1:
            z = d["Zs"][:, 0]
            if e.sum() < 3 or not (z[e].min() < z[~e].min(initial=9)
                                   and z[e].max() > z[~e].max(initial=-9)):
                continue
        elif separated(d):
            continue
        if one_age(d) or len(set(d["x"][e])) < 2:
            continue
        break
    if model == "mix":
        edge, slope, at1 = too_short_mix(d)
        none = bool(at1) and min(slope[j] for j in at1) > -1e-7
        margin = min([abs(slope[j]) for j in at1], default=1)
    else:
        edge, slope = short_ptc(d)
        none, margin = slope < 0, abs(slope)
    stops = search(d, seed=k, count=12)
    best, at = stops[0]
    a, m, s = split(d, at)
    if model == "mix":
        # edge is the best with shares up to 1: the search must not beat it,
        # and must end with a share at 1 exactly where the rule says none
        at_one = bool(np.any(a > 12))
        ok = best <= edge + 1e-7 and (none or best >= edge - 1e-7)
        ok = ok and at_one == none
        found = "a share runs to 1" if at_one else "shares inside"
    else:
        # edge is the proportional hazards limit
        beats = best > edge + 1e-7
        ok = beats != none
        found = "limit beaten" if beats else "limit not beaten"
    key = ("none" if none else "maximum", found)
    tally[key] = tally.get(key, 0) + 1
    if not ok:
        print("DIFFERS", model, law, seed, k, "margin", margin,
              "best - edge", best - edge, flush=True)
print(model, law, seed, tally, flush=True)

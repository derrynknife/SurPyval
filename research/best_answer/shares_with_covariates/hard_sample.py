"""The one sample of check_short.py where the search and the rule differ
(promotion time, LogNormal, seed 203, sample 8), in 60 digits: members of the
model near the proportional hazards limit, from the likelihood as it is
written (log theta + log density - theta F), without natural parameters."""
import numpy as np
import mpmath as mp
from own import sample
from rules import one_age, separated, short_ptc

mp.mp.dps = 60
rng = np.random.default_rng(203)
for k in range(9):        # the draws of check_short.py
    while True:
        d = sample(rng, "ptc", "LogNormal", 12, on_life=False,
                   continuous=k % 2 == 1)
        e = d["kind"] == "o"
        if d["Zs"][:, 0].std() == 0:
            continue
        if k % 2 == 1:
            z = d["Zs"][:, 0]
            if e.sum() < 3 or not (z[e].min() < z[~e].min(initial=9)
                                   and z[e].max() > z[~e].max(initial=-9)):
                continue
        elif separated(d):
            continue
        if one_age(d) or len(set(d["x"][e])) < 2:
            continue
        break
edge, slope = short_ptc(d)
x = [mp.mpf(str(v)) for v in d["x"]]
z = [int(v) for v in d["Zs"][:, 0]]
fail = [str(v) == "o" for v in d["kind"]]
print("x", [str(v) for v in d["x"]], "Z", z, "failed", [int(f) for f in fail])


def L(l1, l2):
    """The best over the two thetas, in closed form at each latency
    (mu, sigma)."""
    s = mp.sqrt(1 / (2 * l2)); mu = l1 * s * s
    F = [mp.erfc(-(mp.log(v) - mu) / s / mp.sqrt(2)) / 2 for v in x]
    f = [mp.exp(-((mp.log(v) - mu) / s) ** 2 / 2) / (v * s * mp.sqrt(2*mp.pi))
         for v in x]
    out = mp.mpf(0)
    for g in (0, 1):
        at = [i for i in range(len(x)) if z[i] == g]
        r = sum(fail[i] for i in at)
        th = r / sum(F[i] for i in at)
        out += sum(mp.log(th * f[i]) for i in at if fail[i]) - r
    return out, s, mu


print("limit", edge, "slope", slope)
b = mp.findroot(lambda b: mp.diff(lambda c: L(c, mp.mpf(10) ** -25)[0], b), 1.5)
for e10 in (-25, -12, -8, -6, -5, -4, -3, -2.5, -2, -1.5, -1):
    l2 = mp.mpf(10) ** e10
    c = mp.findroot(lambda v: mp.diff(lambda w: L(w, l2)[0], v), b)
    v, s, mu = L(c, l2)
    print(f"1/(2 sigma^2) = 1e{e10}: L - limit = {mp.nstr(v - mp.mpf(edge), 8)}"
          f"  sigma {mp.nstr(s, 5)} mu {mp.nstr(mu, 5)}")

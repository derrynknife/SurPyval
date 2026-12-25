"""What the package says of a fit against the search of own.py.
Usage: check_package.py MODEL LAW SEED COUNT. Kinds of sample in turn: groups
with the life by group; groups with one life (mixture) or a covariate that is
a number (the other two); as the first with three groups; as the first with
half as long a follow-up; late entry; some failures known only as an upper
bound."""
import sys
import warnings
import numpy as np
import surpyval as sp
from own import loglik, sample, search, size
from rules import climb

model, law, seed, count = sys.argv[1], sys.argv[2], *map(int, sys.argv[3:5])
F = {"mix": sp.MixtureCure, "ptc": sp.PromotionTimeCure,
     "zi": sp.ZeroInflated}[model](getattr(sp, law))
SHARE = {"mix": "lfp_p", "ptc": "theta", "zi": "f0"}[model]
LIFE = {"Exponential": "failure_rate", "Weibull": "alpha", "LogNormal": "mu",
        "LogLogistic": "alpha", "Gamma": "beta"}[law]
rng = np.random.default_rng([seed, "mix ptc zi".split().index(model)])
tally = {}


def limit(d, p):
    """The likelihood with some share at its end (mixture: 1; zero-inflated:
    0), or theta running to infinity: the best over the ways, from p."""
    ks = d["Zs"].shape[1]
    out = -np.inf
    free = list(range(1 + ks, size(d)))
    if model in ("mix", "zi"):
        end = 45.0 if model == "mix" else -45.0
        G = int(d["g"].max()) + 1
        if len(set(d["Zs"][:, 0])) > G:
            return climb(d, np.r_[end, np.zeros(ks), p[1 + ks:]], free)[0]
        base = np.r_[p[0], p[0] + p[1:1 + ks]]
        for m in range(1, 2 ** G):
            s = np.where([m >> g & 1 for g in range(G)], end,
                         np.clip(base, -8, 8))
            q = np.r_[s[0], s[1:] - s[0], p[1 + ks:]]
            v = climb_groups(d, q, s, end, ks)
            out = max(out, v)
        return out
    # theta to infinity: the proportional hazards limit
    from rules import short_ptc
    if d["Zl"].shape[1] or (d["tl"] > 0).any() or (d["kind"] == "l").any():
        return np.nan
    e = d | {"law": "Exponential" if law == "Exponential" else "Gamma"}
    return short_ptc(e)[0]


def climb_groups(d, q, s, end, ks):
    from scipy import optimize
    fr = np.flatnonzero(s != end)

    def full(v):
        t = s.copy(); t[fr] = v[:len(fr)]
        return np.r_[t[0], t[1:] - t[0], v[len(fr):]]
    f = lambda v: -max(loglik(d, full(v)), -1e10)
    v = np.r_[s[fr], q[1 + ks:]]
    for _ in range(2):
        v = optimize.minimize(f, v, method="BFGS",
                              options=dict(gtol=1e-8)).x
        v = optimize.minimize(f, v, method="Nelder-Mead", options=dict(
            maxiter=3000, xatol=1e-10, fatol=1e-12, adaptive=True)).x
    return -f(v)


for k in range(count):
    kind = k % 6
    while True:
        d = sample(rng, model, law, 16,
                   groups=3 if kind == 2 else 2,
                   on_life=not (kind == 1 and model == "mix"),
                   continuous=kind == 1 and model != "mix",
                   follow=0.5 if kind == 3 else None,
                   late=0.4 if kind == 4 else 0.0,
                   left=0.4 if kind == 5 else 0.0)
        if model == "ptc":
            d["Zl"] = d["Zl"][:, :0]
        if np.linalg.matrix_rank(np.c_[np.ones(16), d["Zs"]]) == 1 + d[
                "Zs"].shape[1] and (d["kind"] == "o").sum() > 2:
            break
    x, c = d["x"], np.select([d["kind"] == "r", d["kind"] == "l"], [1, -1], 0)
    cov = {SHARE: list(range(d["Zs"].shape[1]))}
    if d["Zl"].shape[1]:
        cov[LIFE] = cov[SHARE]
    said, ll, words = "", np.nan, ""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            m = F.fit(x, d["Zs"], c=c, covariates=cov,
                      **({"tl": d["tl"]} if d["tl"].any() else {}))
            said, ll = m.maximum, -m._neg_ll
        except ValueError as error:
            said, words = "refused", str(error)
    note = ""
    if said != "refused":
        stops = search(d, seed=k, count=10)
        best = stops[0][0]
        if best > ll + 1e-6:
            note = f"search higher by {best - ll:.3g}"
        if said == "verified":
            lim = limit(d, stops[0][1])
            if lim > ll + 1e-6:
                note += f" limit higher by {lim - ll:.3g}"
    elif "tightens" in words or "gathers" in words or "last failure" in words:
        said = "refused: no upper limit"
        best = search(d, seed=k, count=10)[0][0]
        note = "" if best > 5 + loglik(d, np.zeros(size(d))) else "low?"
        note = ""
    else:
        stops = search(d, seed=k, count=10)
        lim = limit(d, stops[0][1]) if "group" not in words[:80] else np.nan
        if "No unit failed" in words:
            lim = np.nan
        if np.isfinite(lim) and "covariate separates" not in words:
            if stops[0][0] > lim + 1e-7:
                note = f"refused, search above the limit {stops[0][0]-lim:.3g}"
        said = "refused: " + ("separated" if "separates" in words else
                              "short follow-up" if "sign of" in words else
                              words[20:60])
    if note and said != "not proven" and "no finite" not in said:
        print("CONTRADICTS", model, law, seed, k, said, note, flush=True)
    elif note:
        said += " (search higher)"
    tally[said] = tally.get(said, 0) + 1
print(model, law, seed, dict(sorted(tally.items())), flush=True)

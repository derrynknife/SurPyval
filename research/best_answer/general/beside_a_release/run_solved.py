"""run_solved.py shard of out [every]: a second set beside a release, in the
form of run.py: the families whose fits by maximum likelihood are solved and no
longer searched for, other regressions than the Weibull's, plotted fits and competing risks.
Defaults that changed after 0.36 are given by name, as they were."""

import json
import sys
import zlib

import numpy as np
import run_more as run
import surpyval as sp

#: The regressions by the names that the samples have
REGRESSIONS = {
    "LogisticPO": sp.LogisticPO,
    "LogLogisticPO": sp.PO(sp.LogLogistic),
    "WeibullPO": sp.PO(sp.Weibull),
    "LogLogisticAFT": sp.AFT(sp.LogLogistic),
    "LogNormalAFT": sp.LogNormalAFT,
    "GammaAFT": sp.AFT(sp.Gamma),
    "LogNormalPH": sp.PH(sp.LogNormal),
    "GompertzPH": sp.PH(sp.Gompertz),
    "WeibullAH": sp.AH(sp.Weibull),
    "LogNormalAH": sp.AH(sp.LogNormal),
}
for name, regression in REGRESSIONS.items():
    setattr(sp, name, regression)
SOLVED = ("Normal", "LogNormal", "Logistic", "LogLogistic", "Gamma")


def cases():
    i = 10000
    rows = ("none", "right", "mix", "interval")
    sizes = ("tiny", "small", "mid")
    for law in SOLVED:
        for o in ("plain", "tied", "fixed", "offset", "lfp", "w", "late"):
            for c in rows:
                for size in sizes:
                    yield dict(
                        id=i, t="one", law=law, how="MLE", o=o, c=c, size=size
                    )
                    i += 1
        for o in ("tl", "tr", "both", "zi", "zi+late"):
            if o.startswith("zi") and law in run.LOC:
                continue
            for c in rows:
                for size in sizes:
                    yield dict(
                        id=i, t="one", law=law, how="MLE", o=o, c=c, size=size
                    )
                    i += 1
    for law in REGRESSIONS:
        for o in ("plain", "tied", "w", "tl", "tr", "two"):
            for c in rows:
                for size in ("small", "mid"):
                    yield dict(
                        id=i, t="reg", law=law, how="MLE", o=o, c=c, size=size
                    )
                    i += 1
    for law in SOLVED + ("Weibull", "Gumbel", "Exponential", "Uniform"):
        for o in ("plain", "tied", "offset"):
            for c in ("none", "right", "mix"):
                for size in sizes:
                    yield dict(
                        id=i, t="one", law=law, how="MPP", o=o, c=c, size=size
                    )
                    i += 1
    for k in range(60):
        yield dict(
            id=i,
            t="cr",
            law="CompetingRisks",
            how="-",
            o="plain",
            c="-",
            size=("small", "mid", "big")[k % 3],
        )
        i += 1


def competing(k):
    """``CompetingRisks.df`` differs on purpose, and is not asked for."""
    rng = np.random.default_rng([912800, k["id"]])
    x, _ = run.draw(rng, "Weibull", k["size"])
    x = run.rnd(x, 2)
    e = [None if v == 0 else f"e{v}" for v in rng.integers(0, 3, len(x))]
    out = {"k": k}
    fit = run.tried(lambda: sp.CompetingRisks.fit(x, e, how="Nelson-Aalen"))
    model = fit.pop("v", None)
    out["fit"] = fit
    if model is None:
        return out
    at = [float(v) for v in np.quantile(x, [0.25, 0.5, 0.75])]
    out.update(p=[], max="-", opt="-")
    out["pred"] = run.tried(
        lambda: run.lst([model.cif(at, "e1"), model.cif(at, "e2")])
    )
    out["quant"] = run.tried(lambda: run.lst(model.sf(at)))
    return out


def one(k):
    if k["t"] == "cr":
        return competing(k)
    if k["how"] != "MPP":
        return run.one(k)
    law = getattr(sp, k["law"])
    fit = law.fit
    law.fit = lambda *a, **b: fit(*a, heuristic="Nelson-Aalen", **b)
    try:
        return run.one(k)
    finally:
        del law.fit


if __name__ == "__main__":
    shard, of, path = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
    every = int(sys.argv[4]) if len(sys.argv) > 4 else 1
    with open(path, "w") as out:
        for k in cases():
            # (spread over the shards whatever the order of the cases)
            place = zlib.crc32(str(k["id"]).encode())
            if place % every or place // every % of != shard:
                continue
            try:
                r = one(k)
            except Exception as e:
                r = {"k": k, "broken": f"{type(e).__name__}: {e}"}
            out.write(json.dumps(r, default=str) + "\n")
            out.flush()

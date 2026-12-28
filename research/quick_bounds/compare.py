"""Today's likelihood-ratio bounds and the walk's, end by end.

``python compare.py FAMILY [seeds]`` writes a line for each end: today's, the
walk's, the furthest point of the region that a search from 40 places on its
edge comes to, and what each cost."""

import json
import sys
import time
import warnings

import numpy as np
import walk

import surpyval as sp
from surpyval._likelihood_ratio.engine import LikelihoodRatioSearches as Base

warnings.simplefilter("ignore")
CALLS = [0]


def counted():
    import surpyval.univariate.parametric._likelihood_ratio as a
    import surpyval.univariate.parametric._likelihood_ratio_extended as b
    import surpyval.univariate.regression._likelihood_ratio as c

    for cls in (a.ParametricProblem, b.ExtendedProblem, c.RegionProblem):
        for name in ("full_neg_ll", "lean_neg_ll"):
            if name in cls.__dict__:

                def wrap(f):
                    def g(self, *args):
                        CALLS[0] += 1
                        return f(self, *args)

                    return g

                setattr(cls, name, wrap(cls.__dict__[name]))


def lives(s, n=60):
    r = np.random.default_rng(s)
    k = 2 * n // 3
    return np.concatenate([20 * r.weibull(2, k), 60 * r.weibull(5, n - k)]), r


def one(s, n=60):
    x, r = 20 * np.random.default_rng(s).weibull(2, n), np.random.default_rng(
        s + 100
    )
    Z = r.normal(size=(n, 2))
    x = x * np.exp(-0.2 * Z[:, 0])
    end = r.uniform(15, 60, n)
    return np.minimum(x, end), (x > end).astype(int), Z, r


def fam(name, s):
    """The fit, and the bounds asked for: (label, call)."""
    q, P = np.array([0.1]), dict(method="lr")
    if name in ("ExpoWeibull", "GeneralizedF", "GeneralizedGamma", "Beta4"):
        x, _ = lives(s)
        if name == "ExpoWeibull2":
            x = one(s)[0]
        fit = lambda: getattr(sp, name).fit(x)  # noqa: E731
        pars = list(getattr(sp, name).parameter_names)[:2] if hasattr(
            getattr(sp, name), "parameter_names") else None
    elif name in ("LogNormalOffset", "WeibullOffset", "GammaOffset"):
        x = one(s)[0] + 10
        fit = lambda: getattr(sp, name[:-6]).fit(x, offset=True)  # noqa: E731
        pars = None
    elif name == "WeibullLfpZi":
        x, c, _, r = one(s)
        x = np.concatenate([x, [0] * 4, [80.0] * 20])
        c = np.concatenate([c, [0] * 4, [1] * 20])
        fit = lambda: sp.Weibull.fit(x, c=c, lfp=True, zi=True)  # noqa: E731
        pars = None
    elif name == "Mixture":
        x, _ = lives(s)
        fit = lambda: sp.MixtureModel(dist=sp.Weibull, m=2).fit(x)  # noqa
        pars = None
    elif name in ("WeibullPO", "GammaPH", "WeibullAH", "LogNormalPH"):
        x, c, Z, _ = one(s)
        if name == "WeibullAH":
            Z = np.abs(Z) * 0.02
        fit = lambda: (  # noqa: E731
            sp.PH(sp.Gamma) if name == "GammaPH" else getattr(sp, name)
        ).fit(x, Z, c=c)
        pars = None
    elif name in ("Distributional", "MixtureCure"):
        x, c, Z, _ = one(s)
        if name == "MixtureCure":
            x, c = np.append(x, [80.0] * 20), np.append(c, [1] * 20)
            Z = np.vstack([Z, np.random.default_rng(s + 5).normal(size=(20, 2))])
        f = getattr(sp, name)(sp.Weibull)
        fit = lambda: f.fit(x, Z[:, :1], c=c)  # noqa: E731
        pars = None
    elif name == "CompetingRisks":
        x, c, Z, r = one(s)
        e = np.where(c == 1, None, np.where(r.random(len(x)) < 0.4, "a", "b"))
        fit = lambda: sp.ParametricCompetingRisks.fit(x, e, c=c)  # noqa
        pars = None
    elif name == "Joint":
        from surpyval.degradation import LinearPath
        from surpyval.tests.univariate.joint._fleet import simulate

        items = simulate(s, n=40)
        fit = lambda: sp.JointPH(sp.Weibull, LinearPath()).fit(**items)  # noqa
        pars = None
    return fit, pars


JOBS = []


def recorded():
    """Every end asked of the walk, with what it was asked of."""
    quick = walk.quick

    def q(s, psi, free, crit, d):
        before, t = CALLS[0], time.perf_counter()
        v, why = quick(s, psi, free, crit, d)
        JOBS.append(
            [s, psi, free, crit, d, v, why, CALLS[0] - before,
             time.perf_counter() - t]
        )
        return v, why

    walk.quick = q


def furthest(s, psi, free, crit, d, starts, n=40):
    p = walk._problem(s, free, crit)
    if p.L is None:
        return np.nan
    P = lambda z: d * float(psi(p.theta(z)))  # noqa: E731
    r = np.random.default_rng(0)
    best = -np.inf
    BP = walk.second(P, np.zeros(p.k), 1e-2)
    ways = r.normal(size=(n, p.k))
    for w in ways:
        w = w / np.linalg.norm(w)
        far = walk.ray(p, w)
        z = w * (far or 20 * np.sqrt(2 * p.c))
        for y in (z,):
            if p.F(y) <= p.c * (1 + 1e-9):
                best = max(best, P(y))
            try:
                e, _, _ = walk.newton(p, P, p.c, y, None, np.eye(p.k), BP, 40)
            except np.linalg.LinAlgError:
                continue
            if np.isfinite(P(e.z)) and p.F(e.z) <= p.c * (1 + 1e-6):
                best = max(best, P(e.z))
    return d * best


def asks(m, names):
    if hasattr(m, "cb"):
        pass
    out = []
    for nm in names[:3]:
        out.append((f"param {nm}", lambda nm=nm: m.param_cb(nm, method="lr")))
    return out


def names_of(m):
    for a in ("parameter_names", "param_names"):
        v = getattr(m, a, None)
        if v is not None and not callable(v):
            return list(v)
    v = getattr(m, "param_map", None)
    if v:
        return list(v)
    return list(m.standard_errors().index) if hasattr(
        getattr(m, "standard_errors", lambda: 0)(), "index") else []


def functions(m, name):
    Zs = {"WeibullPO": [[0.5, 0]], "GammaPH": [[0.5, 0]],
          "LogNormalPH": [[0.5, 0]], "WeibullAH": [[0.01, 0.01]],
          "Distributional": [[0.5]], "MixtureCure": [[0.5]]}.get(name)
    if name in ("CompetingRisks", "Joint"):
        return []
    if Zs is None:
        return [("sf", lambda m: m.cb([20.0], on="sf", method="lr")),
                ("qf", lambda m: m.quantile_cb([0.1], method="lr"))]
    return [("sf", lambda m: m.cb([20.0], Zs, on="sf", method="lr")),
            ("qf", lambda m: m.quantile_cb([0.1], Zs, method="lr"))]


def main(name, seeds):
    counted()
    recorded()
    for s in seeds:
        fit, _ = fam(name, s)
        try:
            m = fit()
        except Exception as e:
            print(json.dumps(dict(family=name, seed=s, fit=repr(e)[:80])))
            continue
        names = names_of(m)
        todo = functions(m, name) + [
            (f"param {nm}", lambda m, nm=nm: m.param_cb(nm, method="lr"))
            for nm in names[:3]
        ]
        for label, call in todo:
            row = dict(family=name, seed=s, what=label)
            for way in ("today", "walk"):
                m = fit()
                CALLS[0], t = 0, time.perf_counter()
                JOBS.clear()
                try:
                    if way == "walk":
                        with walk.switched_on():
                            b = call(m)
                    else:
                        b = call(m)
                    row[way] = np.asarray(b, float).ravel().tolist()
                except Exception as e:
                    row[way] = repr(e)[:90]
                row[way + "_calls"] = CALLS[0]
                row[way + "_s"] = round(time.perf_counter() - t, 4)
            ends = []
            for job in list(JOBS):
                srch, psi, free, crit, d, v, why, calls, sec = job
                with np.errstate(all="ignore"), walk._today():
                    try:
                        far = furthest(srch, psi, free, crit, d, [])
                    except Exception as e:
                        far = np.nan
                    # today's of the same end
                    reg = srch._lr_region(free, crit)
                    try:
                        old = srch._cb_lr_psi_bounds(
                            psi, free, crit, d < 0, d > 0,
                            (-1e300, 1e300), *reg)[int(d > 0)]
                    except Exception:
                        old = np.nan
                ends.append(dict(d=d, k=len(free), walk=v, why=why,
                                 calls=calls, s=round(sec, 4), far=far,
                                 today=old))
            row["ends"] = ends
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main(sys.argv[1], [int(v) for v in sys.argv[2:]] or range(3))

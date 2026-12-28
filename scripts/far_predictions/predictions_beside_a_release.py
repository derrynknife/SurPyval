"""Predictions far from the data by the models that a release saved, beside
those of another version of the package.

``old`` fits every case of the conformance registry of the package it runs
with, saves the model (``to_dict``) and its predictions in ``FOLDER``, one
``<case>.old`` each; ``new`` loads those models (``from_dict``) and predicts
again, ``<case>.new``. A case is known by its registry name; ``PART`` of
``PARTS`` takes every so many of them, to run side by side. Run each with the
package it is for first on the path, then ``compare_predictions.py FOLDER``:

    PYTHONPATH=<release> python predictions_beside_a_release.py old FOLDER 0 4
    PYTHONPATH=<checkout> python predictions_beside_a_release.py new FOLDER 0 4

A prediction's key is ``(function, cause or state, factor of the covariates,
factor of the ages)``; its value the numbers, or the error's text, and the
warnings. Numpy's warnings are to be asked again in a process of its own: one
long run can silence them.
"""

import sys, os, pickle, warnings, signal, time
import numpy as np

warnings.simplefilter("ignore")
which, OUT, part, parts = (
    sys.argv[1],
    os.path.join(sys.argv[2], ""),
    int(sys.argv[3]),
    int(sys.argv[4]),
)
os.makedirs(OUT, exist_ok=True)
import surpyval as sp
from surpyval.tests.conformance.registry import CASES
from surpyval.univariate.regression import StepSchedule, CovariatePath

WITH = (
    "regression",
    "causes-regression",
    "counting-regression",
    "states-regression",
)


class TO(BaseException):
    pass


def boom(*a):
    raise TO()


signal.signal(signal.SIGALRM, boom)


def num(v):
    if isinstance(v, tuple):
        return np.concatenate([num(u) for u in v]) if v else np.zeros(0)
    if hasattr(v, "mcf_hat"):
        return np.r_[np.asarray(v.x, float), np.asarray(v.mcf_hat, float)]
    if isinstance(v, dict):
        return np.concatenate([num(v[k]) for k in v])
    a = np.asarray(v)
    if a.dtype.names:
        return np.concatenate(
            [num(a[f]) for f in a.dtype.names if a[f].dtype.kind in "fiu"]
        )
    return a.astype(float).ravel()


def call(f, sec=12):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        signal.alarm(sec)
        try:
            v = num(f())
        except TO:
            v = "timeout"
        except Exception as e:
            v = type(e).__name__ + ": " + str(e)[:200]
        finally:
            signal.alarm(0)
    return v, sorted({(i.category.__name__, str(i.message)[:140]) for i in w})


def evaluate(m, k):
    out = {}
    t0 = time.time()
    x = np.asarray(k["x"], float) if k["x"] is not None else None
    Z = k["Z"]
    kw = k["kw"]
    withz = k["interface"] in WITH
    if x is None:
        return out
    ages = (1e-6, 1e-3, 0.1, 1.0, 10.0, 1e3, 1e6)
    zs = (
        (0.0, 1.0, 10.0, 100.0, -10.0, -100.0, 1000.0, -1000.0)
        if withz and Z is not None
        else (None,)
    )
    names = [(f, None) for f in k["functions"]] + [
        (f, e) for f in k["ef"] for e in k["events"]
    ]
    for z in zs:
        for fn, e in names:
            f = getattr(m, fn, None)
            if f is None:
                continue
            for a in (ages if fn != "qf" else (1.0,)):
                if time.time() - t0 > 400:
                    out["budget"] = ("cut", [])
                    return out
                q = (
                    np.array([1e-6, 0.01, 0.1, 0.5, 0.9, 0.99])
                    if fn == "qf"
                    else x * a
                )
                if k["interface"] == "bivariate" and fn == "qf":
                    continue
                if not withz:
                    out[fn, e, z, a] = call(
                        (lambda: f(q, **kw))
                        if e is None
                        else (lambda: f(q, e, **kw))
                    )
                    continue
                ZZ = np.asarray(Z, float) * z
                if k["style"] == "paired" and fn != "qf":
                    out[fn, e, z, a] = call(
                        (lambda: f(q, ZZ, **kw))
                        if e is None
                        else (lambda: f(q, ZZ, e, **kw))
                    )
                else:
                    rows = ZZ if ZZ.ndim == 2 else ZZ[None, :]
                    out[fn, e, z, a] = call(
                        (lambda: [num(f(q, r, **kw)) for r in rows[:3]])
                        if e is None
                        else (
                            lambda: [num(f(q, r, e, **kw)) for r in rows[:3]]
                        )
                    )
        if withz:
            r = np.atleast_2d(np.asarray(Z, float))[0] * z
            for fn in ("mean", "median"):
                if hasattr(m, fn):
                    out[fn, None, z, 1.0] = call(lambda: getattr(m, fn)(r))
            r2 = np.atleast_2d(np.asarray(Z, float))[-1] * z
            mid = float(np.median(x[np.isfinite(x)]))
            try:
                sch = {
                    "step": StepSchedule.from_changepoints(
                        [0.0, mid], [r, r2]
                    ),
                    "path": CovariatePath.from_points([0.0, mid], [r, r2]),
                }
            except Exception:
                sch = {}
            for nm, sc in sch.items():
                for fn in (
                    "sf_tvc",
                    "ff_tvc",
                    "Hf_tvc",
                    "hf_tvc",
                    "df_tvc",
                    "cif_tvc",
                    "mcf_tvc",
                    "iif_tvc",
                ):
                    if hasattr(m, fn):
                        for a in ages:
                            q = x * a
                            out[fn + "|" + nm, None, z, a] = (
                                call(lambda: getattr(m, fn)(q, sc, **kw))
                                if not k["ef"] or fn != "cif_tvc"
                                else call(
                                    lambda: getattr(m, fn)(
                                        q, sc, k["events"][0], **kw
                                    )
                                )
                            )
                for fn in ("mean_tvc", "qf_tvc"):
                    if hasattr(m, fn):
                        out[fn + "|" + nm, None, z, 1.0] = call(
                            (lambda: m.mean_tvc(sc))
                            if fn == "mean_tvc"
                            else (
                                lambda: m.qf_tvc(np.array([0.1, 0.5, 0.9]), sc)
                            )
                        )
        else:
            for fn in ("mean", "median", "mtbf"):
                if hasattr(m, fn):
                    out[fn, None, z, 1.0] = call(lambda: getattr(m, fn)())
    return out


for j, c in enumerate(CASES):
    if j % parts != part:
        continue
    path = OUT + c.name.replace("/", "_")
    t0 = time.time()
    r = {}
    try:
        m = c.fit(c.data())
    except Exception as e:
        m = None
        r["fit"] = "E " + str(e)[:150]
    if which == "old":
        k = dict(
            interface=c.interface,
            x=c.x,
            Z=c.Z,
            kw=dict(c.call_kwargs),
            functions=list(c.functions),
            ef=list(c.event_functions),
            events=list(c.events),
            style=c.z_style,
        )
        r["k"] = k
        if m is None:
            pickle.dump(r, open(path + ".old", "wb"))
            print("old", c.name, r["fit"], flush=True)
            continue
        r["params"] = (
            None
            if getattr(m, "params", None) is None
            else num(m.params) if not isinstance(m.params, str) else None
        )
        try:
            r["dict"] = m.to_dict()
            pickle.dumps(r["dict"])
        except Exception as e:
            r.pop("dict", None)
            r["ser"] = str(e)[:200]
        r["own"] = evaluate(m, k)
        pickle.dump(r, open(path + ".old", "wb"))
        print(
            "old",
            c.name,
            len(r["own"]),
            r.get("ser", "")[:60],
            round(time.time() - t0, 1),
            flush=True,
        )
    else:
        if not os.path.exists(path + ".old"):
            continue
        o = pickle.load(open(path + ".old", "rb"))
        if "own" not in o:
            continue
        if "dict" in o:
            try:
                r["loaded"] = evaluate(sp.from_dict(o["dict"]), o["k"])
            except Exception as e:
                r["ser"] = type(e).__name__ + ": " + str(e)[:200]
        if "loaded" not in r and m is not None:
            r["own"] = evaluate(m, o["k"])
        if m is not None:
            try:
                r["params"] = num(m.params)
            except Exception:
                pass
        pickle.dump(r, open(path + ".new", "wb"))
        print(
            "new",
            c.name,
            "loaded" if "loaded" in r else "own",
            r.get("ser", "")[:80],
            round(time.time() - t0, 1),
            flush=True,
        )

"""python run.py one|reg FIRST LAST OUT, once with each version on PYTHONPATH:
a line for each fit, with what it says, its warnings, its time, or the error
and where it was raised."""

import json, os, signal, sys, time, traceback, warnings
import numpy as np
import surpyval as sp
from data import one, reg

LIMIT = 90
ASK = os.environ.get("ASK", "")
ONLY = os.environ.get("ONLY", "")
OTHERS = ("MPS", "MSE", "MPP", "MOM")


class Late(BaseException):
    pass


def late(*_):
    raise Late


signal.signal(signal.SIGALRM, late)


def fitter(which, name, kind):
    if which == "one":
        return getattr(sp, name)
    if kind == "AcceleratedLife":
        base, life = name.split()
        import surpyval.life_models as life_models

        return sp.AcceleratedLife(
            getattr(sp, base), getattr(life_models, life)
        )
    if kind in (
        "PH",
        "AFT",
        "PO",
        "AH",
        "Distributional",
        "MixtureCure",
        "PromotionTimeCure",
        "ZeroInflated",
        "Frailty",
    ):
        found = getattr(sp, name + kind, None)
        if found is None and kind != "Frailty":
            found = getattr(sp, kind)(getattr(sp, name))
        return found
    return getattr(sp, kind)


def arrays(call, dist, which):
    out = {
        k: np.array(v) if isinstance(v, list) else v for k, v in call.items()
    }
    names = list(
        getattr(dist, "parameter_names", None)
        or getattr(getattr(dist, "dist", None), "parameter_names", [])
    )
    if "fixed" in out:
        out["fixed"] = {names[-1] if names else "beta": out["fixed"]}
    if "init" in out:
        out["init"] = [out["init"]] * max(len(names), 1)
    return out


def number(f):
    try:
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return float(np.ravel(f())[0])
    except Exception as e:
        return "ERR " + type(e).__name__ + ": " + str(e)[:160]


def error(e):
    ours = [f for f in traceback.extract_tb(e.__traceback__)]
    last = ours[-1]
    mine = [f for f in ours if "surpyval" in f.filename][-1:]
    where = (
        lambda f: f.filename.split("site-packages/")[-1].split("surpyval/", 1)[
            -1
        ]
        + ":"
        + f.name
    )
    return dict(
        error=type(e).__name__,
        bases=[b.__name__ for b in type(e).__mro__[1:4]],
        text=str(e)[:500],
        raised=where(last),
        inside="surpyval" in last.filename,
        ours=where(mine[0]) if mine else None,
    )


if __name__ == "__main__":
    which, first, last, out = (
        sys.argv[1],
        int(sys.argv[2]),
        int(sys.argv[3]),
        open(sys.argv[4], "w"),
    )
    make = {"one": one, "reg": reg}[which]
    for seed in range(first, last):
        name, kind, call = make(seed)
        # (the fits by a method other than maximum likelihood can be asked of
        # a version of their own)
        if ONLY and name != ONLY:
            continue
        if ASK and (kind.split()[0] in OTHERS) != (ASK == "others"):
            continue
        start = time.time()
        with warnings.catch_warnings(record=True) as said:
            warnings.simplefilter("always")
            try:
                signal.alarm(LIMIT)
                d = fitter(which, name, kind)
                if d is None:
                    continue
                m = d.fit(**arrays(call, d, which))
                took = time.time() - start
                texts = [
                    v.category.__name__ + ": " + str(v.message)[:300]
                    for v in said
                    if not issubclass(v.category, DeprecationWarning)
                ]
                params = np.ravel(
                    np.asarray(
                        getattr(m, "params", getattr(m, "beta", [])), float
                    )
                ).tolist()
                f = getattr(getattr(m, "res", None), "fun", None)
                rec = dict(
                    maximum=str(getattr(m, "maximum", None)),
                    exists=str(getattr(m, "maximum_exists", None)),
                    params=params,
                    ll=number(lambda: -m.neg_ll()),
                    fun=number(lambda: f) if f is not None else None,
                    extra=[
                        (
                            number(lambda: getattr(m, q))
                            if hasattr(m, q)
                            else None
                        )
                        for q in ("gamma", "lfp_p", "f0")
                    ],
                    warned=texts,
                )
                if which == "one":
                    q = (
                        float(np.ravel(m.qf(0.4))[0])
                        if hasattr(m, "qf")
                        else 1.0
                    )
                    rec["sf"] = number(lambda: m.sf([q]))
                    rec["cb"] = number(lambda: m.cb([q]))
                rec["text"] = number(lambda: len(repr(m)))
                signal.alarm(0)
            except Late:
                rec, took = dict(late=True), LIMIT
            except Exception as e:
                signal.alarm(0)
                took = time.time() - start
                rec = error(e)
        out.write(json.dumps([seed, name, kind, round(took, 2), rec]) + "\n")
        out.flush()

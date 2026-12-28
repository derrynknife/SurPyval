"""Each case's bound as the package gives it: ends, warnings, seconds, likelihoods and gradients. python today.py out.pkl i n [ids]"""

import sys, os, time, pickle, signal, warnings

sys.path.insert(0, os.path.dirname(__file__))
import numpy as np
from cases import CASES
from surpyval._likelihood_ratio import profile
from surpyval.tests.conformance.registry import CASE_BY_NAME, fitted

door = profile.profile_bounds
calls = []


def wrapped(region, psi, alpha_ci, bound, *a, **k):
    n = [0, 0]
    f, g = region.neg_ll, region.neg_ll_grad

    def nf(t):
        n[0] += 1
        return f(t)

    def ng(t):
        n[1] += 1
        return g(t)

    region.neg_ll = nf
    if g is not None:
        region.neg_ll_grad = ng
    t = time.time()
    rec = dict(
        psi=psi if isinstance(psi, str) else "function",
        alpha=alpha_ci,
        bound=bound,
        crit=None,
        names=region.names,
        params=region.params.tolist(),
        held=sorted(region._held_idx),
        grad=g is not None,
    )
    try:
        out = door(region, psi, alpha_ci, bound, *a, **k)
        rec["ends"] = np.asarray(out, float).tolist()
        return out
    finally:
        region.neg_ll = f
        region.neg_ll_grad = g
        rec.update(sec=time.time() - t, nll=n[0], ngrad=n[1])
        calls.append((rec, region, psi))


def patch():
    for m in list(sys.modules.values()):
        for nm in ("profile_bounds",):
            if getattr(m, nm, None) is door:
                setattr(m, nm, wrapped)


patch()


class Late(BaseException):
    pass


def alarm(*_):
    raise Late


signal.signal(signal.SIGALRM, alarm)


def run(case, limit):
    i, name, method, args, alpha, side = case
    m = (
        __import__("hard").model(name[1:])
        if name[0] == "*"
        else fitted(CASE_BY_NAME[name])
    )
    patch()
    calls.clear()
    out = dict(case=case, fit=getattr(m, "maximum", None))
    t = time.time()
    signal.alarm(limit)
    with warnings.catch_warnings(record=True) as W:
        warnings.simplefilter("always")
        try:
            out["result"] = np.asarray(
                getattr(m, method)(
                    *args, alpha_ci=alpha, bound=side, method="lr"
                ),
                float,
            ).tolist()
        except Late:
            out["result"] = "stopped at %ds" % limit
        except Exception as e:
            out["result"] = repr(e)[:200]
        finally:
            signal.alarm(0)
    out.update(
        sec=time.time() - t,
        warn=[str(w.message) for w in W],
        calls=[c[0] for c in calls],
    )
    return out, list(calls)


if __name__ == "__main__":
    path, i, n = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    ids = [int(v) for v in sys.argv[4:]]
    R = []
    for c in [c for c in CASES if (not ids and c[0] < 100) or c[0] in ids][
        i::n
    ]:
        r, _ = run(c, 900 if c[0] >= 100 else 300)
        R.append(r)
        pickle.dump(R, open(path, "wb"))
        print(
            c[0],
            c[1],
            c[2],
            c[3],
            c[4],
            c[5],
            "|",
            r["result"],
            "| %.2fs" % r["sec"],
            "nll",
            sum(k["nll"] for k in r["calls"]),
            "grad",
            sum(k["ngrad"] for k in r["calls"]),
            "doors",
            len(r["calls"]),
            "warn",
            len(r["warn"]),
            flush=True,
        )

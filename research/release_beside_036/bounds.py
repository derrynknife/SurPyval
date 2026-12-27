"""python bounds.py FIRST LAST OUT, once with each version on PYTHONPATH: the
standard errors and the Wald and likelihood-ratio bounds of the one-sample fits
by maximum likelihood of ``data.one``. ``bounds.py cmp A.. -- B..`` compares.
"""

import collections, json, os, signal, sys, time, warnings
import numpy as np

LIMIT = 60


def main(first, last, out):
    import surpyval as sp
    from data import one
    from run import Late, arrays

    out = open(out, "w")
    for seed in range(first, last):
        name, kind, call = one(seed)
        if not kind.startswith("MLE") or len(call["x"]) > 45:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            d = getattr(sp, name)
            try:
                signal.alarm(LIMIT)
                m = d.fit(**arrays(call, d, "one"))
                signal.alarm(0)
            except (Late, Exception):
                signal.alarm(0)
                continue
            q = float(np.ravel(m.qf(0.4))[0])
            par = getattr(d, "parameter_names", None) or ["?"]
            ask = {
                "se": lambda: (
                    list(m.standard_errors().values())
                    if isinstance(m.standard_errors(), dict)
                    else m.standard_errors()
                ),
                "sf wald": lambda: m.cb([q]),
                "hf wald": lambda: m.cb([q], on="hf"),
                "first wald": lambda: m.param_cb(par[0]),
                "last wald": lambda: m.param_cb(par[-1]),
                "quantile wald": lambda: m.quantile_cb(0.1),
                "sf lr": lambda: m.cb([q], method="lr"),
                "last lr": lambda: m.param_cb(par[-1], method="lr"),
                "first lr": lambda: m.param_cb(par[0], method="lr"),
                "mean cb": lambda: m.mean_cb(),
                "median cb": lambda: m.median_cb(),
                "covariance": lambda: m.covariance(),
                "aic bic": lambda: [m.aic(), m.bic()],
                "sf": lambda: m.sf([q]),
                "mean": lambda: m.mean(),
                "summary": lambda: len(str(m.summary())) * 0.0,
            }
            rec = dict(
                maximum=m.maximum,
                params=[float(v) for v in m.params],
                extra=[float(m.gamma), float(m.lfp_p), float(m.f0)],
                ll=-float(m.neg_ll()),
                q=q,
            )
            for what, f in ask.items():
                start = time.time()
                with warnings.catch_warnings(record=True) as said:
                    warnings.simplefilter("always")
                    try:
                        signal.alarm(LIMIT)
                        v = np.ravel(np.asarray(f(), float)).tolist()
                    except Late:
                        v = "LATE"
                    except Exception as e:
                        v = "ERR " + type(e).__name__ + ": " + str(e)[:160]
                    signal.alarm(0)
                rec[what] = [
                    v,
                    round(time.time() - start, 2),
                    [
                        str(w.message)[:160]
                        for w in said
                        if w.category is not DeprecationWarning
                    ],
                ]
        out.write(json.dumps([seed, name, kind, 0, rec]) + "\n")
        out.flush()


def compare(a, b):
    def load(fs):
        return {q[0]: q for f in fs for q in map(json.loads, open(f))}

    A, B = load(a), load(b)
    S, C = collections.defaultdict(list), collections.Counter()
    for k in sorted(A.keys() & B.keys()):
        (_, n, kind, _, p), (_, _, _, _, q) = A[k], B[k]
        u, v = (np.array(r["params"] + r["extra"], float) for r in (p, q))
        with np.errstate(all="ignore"):
            same = bool(
                np.all(
                    (np.abs(u - v) <= 1e-4 * np.maximum(np.abs(u), np.abs(v)))
                    | (u == v)
                )
            )
        fine = q["maximum"] not in ("no finite maximum",)
        C["fits"] += 1
        C["same estimates"] += same
        for what in p:
            if what in ("maximum", "params", "extra", "ll", "q"):
                continue
            (x, tx, wx), (y, ty, wy) = p[what], q[what]
            key = (k, n, kind, q["maximum"])
            if ty > 10 and ty > 3 * tx:
                S[what + ": slow"].append((key, tx, ty))
            if isinstance(x, str) or isinstance(y, str):
                if isinstance(y, str) and not isinstance(x, str):
                    S[
                        what
                        + (
                            ": RAISES NOW"
                            if fine
                            else ": raises now, no finite maximum"
                        )
                    ].append((key, x, y))
                continue
            x, y = np.array(x, float), np.array(y, float)
            if x.shape != y.shape:
                S[what + ": other shape"].append((key, x.tolist(), y.tolist()))
                continue
            if np.any(np.isnan(y) & ~np.isnan(x)):
                S[what + ": NAN NOW" + ("" if wy else ", SILENT")].append(
                    (key, x.tolist(), y.tolist(), wy[:1])
                )
                continue
            with np.errstate(all="ignore"):
                off = np.abs(x - y) > 1e-2 * np.maximum(
                    np.maximum(np.abs(x), np.abs(y)), 1e-9
                )
            off &= ~(np.isnan(x) & np.isnan(y)) & (x != y)
            if same and fine and np.any(off | (np.isinf(x) != np.isinf(y))):
                S[what + ": DIFFERS" + ("" if wy else ", silent")].append(
                    (key, x.tolist(), y.tolist(), wx[:1], wy[:1])
                )
            elif same:
                C["bounds alike"] += 1
    print(dict(C))
    for w in sorted(S):
        print("==", w, len(S[w]))
        for r in S[w][: int(os.environ.get("SHOW", 6))]:
            print("    ", str(r)[:480])


if __name__ == "__main__":
    if sys.argv[1] == "cmp":
        i = sys.argv.index("--")
        compare(sys.argv[2:i], sys.argv[i + 1 :])
    else:
        main(int(sys.argv[1]), int(sys.argv[2]), sys.argv[3])

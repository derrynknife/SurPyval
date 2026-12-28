"""Random small samples, their likelihood-ratio bounds by any version of the
package, and the referee's verdict on each end.

    PYTHONPATH=<a checkout> python study.py run  OUT.jsonl FIRST LAST [STEP]
    python study.py judge OUT.jsonl VERDICTS.jsonl [PART PARTS]
    python study.py table VERDICTS.jsonl [VERDICTS.jsonl ...]

``run`` fits data set ``i`` and asks for its bounds; the data and the questions
depend on ``i`` alone, so that versions are asked the same. ``judge`` needs no
version of the package: it works from the data and the estimates that are
written down. ``table`` counts; an end that is wrong with no warning is listed.
"""

from __future__ import annotations

import collections
import json
import math
import signal
import sys
import time
import warnings

import numpy as np

SEED = 2521
NAMES = [
    "ExpoWeibull",
    "GeneralizedGamma",
    "GeneralizedF",
    "Beta",
    "Gompertz",
    "Gamma",
    "InverseGaussian",
    "BirnbaumSaunders",
    "ExpoWeibull",
    "GeneralizedGamma",
    "Weibull",
    "LogNormal",
    "LogLogistic",
    "Gumbel",
    "Normal",
    "Logistic",
    "GumbelLEV",
]
KINDS = (
    "complete",
    "right",
    "random",
    "left",
    "interval",
    "mixed",
    "entry",
    "exit",
    "window",
    "counts",
)
LEVELS = (0.2, 0.05, 0.01)
CALL = 120  # seconds


def truth(name, rng):
    """Random numbers from a member, as a function of uniforms."""
    from scipy import stats as st

    def ln(lo, hi):
        return math.exp(rng.uniform(math.log(lo), math.log(hi)))

    scale = 10.0 ** rng.uniform(-1, 3)
    if name == "ExpoWeibull":
        a, b = ln(0.3, 4), ln(0.6, 5)
        return st.exponweib(a, b, scale=scale).ppf
    if name in ("GeneralizedGamma", "GeneralizedF"):
        a, b = ln(0.3, 5), ln(0.5, 3) * rng.choice([1, 1, -1])
        return st.gengamma(a, b, scale=scale).ppf
    if name == "Beta":
        return st.beta(ln(0.4, 8), ln(0.4, 8)).ppf
    if name == "Gompertz":
        return st.gompertz(ln(0.01, 3), scale=scale).ppf
    if name == "Gamma":
        return st.gamma(ln(0.4, 10), scale=scale).ppf
    if name == "InverseGaussian":
        return st.invgauss(ln(0.1, 4), scale=scale).ppf
    if name == "BirnbaumSaunders":
        return st.fatiguelife(ln(0.2, 3), scale=scale).ppf
    if name == "Weibull":
        return st.weibull_min(ln(0.5, 5), scale=scale).ppf
    if name == "LogNormal":
        return st.lognorm(ln(0.2, 2), scale=scale).ppf
    if name == "LogLogistic":
        return st.fisk(ln(0.7, 6), scale=scale).ppf
    line = {
        "Gumbel": st.gumbel_l,
        "GumbelLEV": st.gumbel_r,
        "Normal": st.norm,
        "Logistic": st.logistic,
    }[name]
    return line(scale * rng.uniform(-3, 8), scale).ppf


def draw(i):
    """``(family, kind, fit arguments, questions)`` of data set ``i``."""
    name = NAMES[i % len(NAMES)]
    kind = KINDS[(i // len(NAMES)) % len(KINDS)]
    rng = np.random.default_rng([SEED, i])
    line = name in ("Gumbel", "GumbelLEV", "Normal", "Logistic")
    while True:
        n = int(round(math.exp(rng.uniform(math.log(5), math.log(60)))))
        qf = truth(name, rng)
        u = rng.random(n)
        tl = tr = None
        if kind in ("entry", "window"):
            low = rng.uniform(0.05, 0.6) * rng.random(n)
            tl = np.asarray(qf(low), float)
        if kind in ("exit", "window"):
            high = 1 - rng.uniform(0.05, 0.6) * rng.random(n)
            tr = np.asarray(qf(high), float)
        lo = low if tl is not None else 0.0
        hi = high if tr is not None else 1.0
        x = np.asarray(qf(lo + (hi - lo) * u), float)
        c = np.zeros(n, int)
        xr = None
        times = None
        if kind in ("right", "mixed", "entry"):
            end = np.quantile(x, rng.uniform(0.4, 1.0))
            c = (x > end).astype(int)
            x = np.minimum(x, end)
            if tl is not None:
                x = np.maximum(x, tl)
                keep = x > tl
                x, c, tl = x[keep], c[keep], tl[keep]
        if kind == "random":
            stop = np.asarray(qf(rng.random(n) ** rng.uniform(0.3, 1)), float)
            c = (x > stop).astype(int)
            x = np.minimum(x, stop)
        if kind in ("left", "mixed"):
            start = np.quantile(x, rng.uniform(0.0, 0.4))
            c = np.where((x < start) & (c == 0), -1, c)
            x = np.where(c == -1, start, x)
        if kind in ("interval", "mixed"):
            looks = int(rng.integers(3, 12))
            first = x.min() - 0.1 * np.ptp(x) if line else 0.0
            last = np.quantile(x, 0.95) if name != "Beta" else 1.0
            edges = np.linspace(first, last, looks + 1)
            k = np.clip(np.searchsorted(edges, x), 1, looks)
            seen = (c == 0) & (x <= edges[-1])
            if kind == "mixed":
                seen &= rng.random(len(x)) < 0.5
            xr = np.where(seen, edges[k], x)
            x = np.where(seen, edges[k - 1], x)
            c = np.where(seen, 2, c)
            if kind == "interval":
                c = np.where(~seen, 1, c)
                x = np.where(~seen, edges[-1], x)
                xr = np.where(~seen, edges[-1], xr)
        count = None
        if kind == "counts":
            digits = 1 - int(np.floor(np.log10(np.std(x) + 1e-300)))
            x = np.round(x, digits)
            if not line:
                x = np.maximum(x, 10.0**-digits)
            if name == "Beta":
                x = np.clip(x, 0.01, 0.99)
            x, count = np.unique(x, return_counts=True)
            c = np.zeros(len(x), int)
        fails = np.unique(x[(c == 0) | (c == 2)])
        if len(fails) < 3 or not np.all(np.isfinite(x)):
            continue
        if name == "Beta" and (x.max() >= 1 or x.min() < 0):
            if not np.all((c == 2) | ((x > 0) & (x < 1))):
                continue
        break
    known = np.sort(np.where(c == 2, x if xr is None else (x + xr) / 2, x))
    at = float(known[int(rng.uniform(0.05, 1.0) * (len(known) - 1))])
    if rng.random() < 0.25:
        at *= float(rng.uniform(0.6, 1.3)) if name != "Beta" else 0.9
    p = float(np.round(rng.choice([0.01, 0.05, 0.1, 0.5, 0.632, 0.9]), 3))
    sides = ("two-sided", "two-sided", "lower", "upper")
    asks = []
    for what in ("param", "param", "sf", "quantile"):
        asks.append(
            [
                what,
                {"sf": at, "quantile": p}.get(what, int(rng.integers(0, 12))),
                float(rng.choice(LEVELS)),
                str(rng.choice(sides)),
            ]
        )
    data = {"x": x.tolist(), "c": c.tolist()}
    if xr is not None:
        two = np.column_stack([x, xr])
        data["x"] = [
            [float(a), float(b)] if k == 2 else float(a)
            for (a, b), k in zip(two, c)
        ]
    if count is not None:
        data["n"] = count.tolist()
    if tl is not None:
        data["tl"] = tl.tolist()
    if tr is not None:
        data["tr"] = tr.tolist()
    return name, kind, data, asks


class Late(BaseException):
    pass


def _ring(*_):
    raise Late


def _ask(call):
    begun = time.perf_counter()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        signal.setitimer(signal.ITIMER_REAL, CALL)
        try:
            out = np.ravel(np.asarray(call(), float)).tolist()
            state = "ok"
        except Late:
            out, state = None, "late"
        except Exception as e:
            out, state = f"{type(e).__name__}: {str(e)[:300]}", "error"
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
    words = sorted(
        {
            str(w.message)[:400]
            for w in said
            if "encountered in" not in str(w.message)
        }
    )
    return state, out, words, time.perf_counter() - begun


def run(path, first, last, step=1):
    import surpyval as sp

    signal.signal(signal.SIGALRM, _ring)
    with open(path, "a") as f:
        for i in range(first, last, step):
            name, kind, data, asks = draw(i)
            dist = getattr(sp, name)
            kept = {}

            def fit():
                kept["m"] = dist.fit(**data)
                return kept["m"].params

            state, out, words, took = _ask(fit)
            line = {
                "i": i,
                "family": name,
                "kind": kind,
                "fit": [state, out, words, took],
                "bounds": [],
            }
            if state == "ok":
                m = kept["m"]
                m._ensure_surv_data()
                s = m.surv_data
                line["data"] = [np.asarray(v).tolist() for v in s.x], (
                    np.asarray(s.c).tolist(),
                    np.asarray(s.n).tolist(),
                    np.asarray(s.t).tolist(),
                )
                line["maximum"] = str(getattr(m, "maximum", None))
                names = list(dist.param_map)
                for what, at, alpha, side in asks:
                    if what == "param":
                        at = names[at % len(names)]
                        given = dict(alpha_ci=alpha, bound=side, method="lr")

                        def call():
                            return m.param_cb(at, **given)

                    elif what == "sf":
                        given = dict(alpha_ci=alpha, bound=side, method="lr")

                        def call():
                            return m.cb([at], on="sf", **given)

                    else:
                        given = dict(alpha_ci=alpha, bound=side, method="lr")

                        def call():
                            return m.quantile_cb([at], **given)

                    line["bounds"].append([what, at, alpha, side, *_ask(call)])
            f.write(json.dumps(line) + "\n")
            f.flush()


def judge(path, out, part=0, parts=1):
    from families import FAMILIES
    from referee import Data, Referee

    np.seterr(all="ignore")
    signal.signal(signal.SIGALRM, _ring)
    with open(path) as f:
        lines = [json.loads(line) for line in f]
    with open(out, "a") as g:
        for line in lines:
            if line["i"] % parts != part or line["fit"][0] != "ok":
                continue
            x, (c, n, t) = line["data"]
            x = np.asarray(x, float)
            r = None
            for what, at, alpha, side, state, b, words, took in line["bounds"]:
                ends = ("lower", "upper") if side == "two-sided" else (side,)
                for k, end in enumerate(ends):
                    row = {
                        "i": line["i"],
                        "family": line["family"],
                        "kind": line["kind"],
                        "n": float(np.sum(n)),
                        "maximum": line["maximum"],
                        "ask": [what, at, alpha, side, end],
                        "warned": bool(words) or state != "ok",
                        "state": state,
                        "took": took,
                        "words": words,
                    }
                    if state == "ok":
                        begun = time.perf_counter()
                        signal.setitimer(signal.ITIMER_REAL, 600)
                        try:
                            if r is None:
                                r = Referee(
                                    FAMILIES[line["family"]](),
                                    Data(x, c, n, t),
                                    line["fit"][1],
                                )
                            said, e = r.judge(
                                (what, at),
                                alpha,
                                end,
                                b[k],
                                side == "two-sided",
                            )
                            row.update(
                                verdict=said,
                                bound=b[k],
                                end=e.value,
                                critical=e.critical,
                                fit_deviance=r.deviance_of_fit,
                                th=(
                                    None
                                    if e.th is None
                                    else [e.th[0], e.th[1].tolist()]
                                ),
                            )
                            if said in ("short", "wide") and e.th is not None:
                                row["exact"] = float(r.exact(e.th))
                        except Late:
                            row["verdict"] = "referee late"
                        except Exception as err:
                            row["verdict"] = "referee failed"
                            row["error"] = f"{type(err).__name__}: {err}"
                        finally:
                            signal.setitimer(signal.ITIMER_REAL, 0)
                        row["judged_in"] = time.perf_counter() - begun
                    else:
                        row["verdict"] = state
                    g.write(json.dumps(row) + "\n")
                    g.flush()


#: (a huge number for no end, or a tiny one for 0, is a known limit)
GOOD = ("right", "right (a gap)", "far where none")


def table(*paths):
    for path in paths:
        with open(path) as f:
            rows = [json.loads(line) for line in f]
        print(path, len(rows), "ends")
        count = collections.Counter(
            (r["verdict"], "warned" if r["warned"] else "silent") for r in rows
        )
        for (said, how), k in sorted(count.items(), key=lambda q: -q[1]):
            print(f"  {k:6d}  {said:18s} {how}")
        spent = collections.defaultdict(list)
        for r in rows:
            spent[r["family"]].append(r["took"])
        for name, s in spent.items():
            print(
                f"  {name:18s} {len(s):5d} ends, a call: median "
                f"{np.median(s):.2f} s, mean {np.mean(s):.2f}, "
                f"most {np.max(s):.1f}"
            )
        for r in rows:
            if not r["warned"] and r["verdict"] not in GOOD:
                print(
                    "  SILENT",
                    r["i"],
                    r["family"],
                    r["kind"],
                    f"n={r['n']:.0f}",
                    r["ask"],
                    r["verdict"],
                    r.get("bound"),
                    "end",
                    r.get("end"),
                    "exact",
                    r.get("exact"),
                    r.get("critical"),
                    r["maximum"],
                    r.get("error", ""),
                )


if __name__ == "__main__":
    what, *args = sys.argv[1:]
    if what == "run":
        run(args[0], *map(int, args[1:]))
    elif what == "judge":
        judge(args[0], args[1], *map(int, args[2:]))
    else:
        table(*args)

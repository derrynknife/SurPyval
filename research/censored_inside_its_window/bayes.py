"""The Bayesian fits, one after another, and their likelihood at fixed parameters."""

import sys, signal

which = sys.argv[1:]
part = int(sys.argv[2]) if len(sys.argv) > 2 else 0


def late(*a):
    raise TimeoutError("120 s")


signal.signal(signal.SIGALRM, late)
sys.argv = ["x", "none", "200"]
from own import *
import inspect
from surpyval.bayes import LogLikelihood, log_likelihood_fn
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter


def form(n, q):
    F = getattr(sp, n)
    k = {a: np.array(b, float) if a != "c" else b for a, b in q.items()}
    if getattr(F, "discrete", False) or n in (
        "Geometric",
        "Poisson",
        "NegativeBinomial",
        "DiscreteWeibull",
        "BetaGeometric",
        "Binomial",
        "Bernoulli",
        "LogarithmicSeries",
        "Zipf",
    ):
        for a in ("x", "tl", "tr"):
            if a in k:
                k[a] = np.ceil(k[a] * 3)
    elif n.startswith("Beta"):
        for a in ("x", "tl", "tr"):
            if a in k:
                k[a] = k[a] / 60
    return k


bad = []
no = {}
if "ll" in which:
    done = 0
    for n in sorted(dir(sp)):
        F = getattr(sp, n)
        if n.endswith("_") or not isinstance(F, ParametricFitter):
            continue
        for kind in "LRS":
            a, b, Z, e = data(kind)
            try:
                fa, fb = (log_likelihood_fn(F, **form(n, q)) for q in (a, b))
            except Exception as ex:
                no.setdefault(short(ex)[:120].replace(n, "<name>"), []).append(
                    n + kind
                )
                continue
            try:
                m = sp.__dict__[n].fit(**form(n, a))
                P = np.atleast_1d(np.asarray(m.params, float))
            except Exception as ex:
                P = np.array([0.3, 0.6, 0.4, 0.9])[: fa.k]
            for f in (1.0, 1.07, 0.95):
                try:
                    A, B = (float(np.ravel(g(P * f))[0]) for g in (fa, fb))
                    done += 1
                except Exception as ex:
                    no.setdefault(short(ex)[:120], []).append(n + kind)
                    break
                if not (
                    np.isclose(A, B, rtol=1e-9, atol=1e-8)
                    or A == B
                    or (np.isnan(A) and np.isnan(B))
                ):
                    bad.append((n, kind, f, A, B))
                if not np.isfinite(A) and f == 1.0:
                    no.setdefault("not finite at the params", []).append(
                        n + kind
                    )
    print("log_likelihood_fn:", done, "compared; differ:", bad)
    for k, v in no.items():
        print("  none:", k, v)
if "fit" in which:
    from surpyval import prior

    for num, n in enumerate(sorted(dir(sp))):
        F = getattr(sp, n)
        if (
            len(which) < 3
            and num % 2 != part
            or len(which) > 2
            and n != which[2]
        ):
            continue
        if (
            n.endswith("_")
            or isinstance(F, type)
            or not hasattr(F, "fit_bayes")
            or "recurrent" in type(F).__module__
        ):
            continue
        try:
            par = inspect.signature(F.fit_bayes).parameters
        except Exception:
            continue
        if "tl" not in par:
            no.setdefault("no tl in its fit_bayes", []).append(n)
            continue
        reg = "Z" in par
        for kind in "LR":
            a, b, Z, e = data(kind)
            out = []
            if "Cure" in n and kind != "L":
                for q in (a, b):
                    q["c"][-6:] = 1
            for q in (a, b):
                k = form(n, q)
                signal.alarm(120)
                if reg:
                    k["Z"] = Z
                try:
                    try:
                        m = F.fit_bayes(**k)
                    except ValueError as ex:
                        if "no prior" not in str(ex) and "prior" not in str(
                            ex
                        ):
                            raise
                        g = F.fit(**k)
                        P = np.ravel(np.asarray(g.params, float))
                        names = list(
                            getattr(
                                g,
                                "parameter_names",
                                getattr(F, "parameter_names", []),
                            )
                        )
                        pr = {
                            u: (
                                prior.around(
                                    float(v),
                                    between=(float(v) * 0.3, float(v) * 3),
                                )
                                if v > 0
                                else prior.around(
                                    float(v),
                                    between=(float(v) - 2, float(v) + 2),
                                )
                            )
                            for u, v in zip(names, P)
                        }
                        m = F.fit_bayes(priors=pr, **k)
                    for w in (
                        (grid,),
                        (grid, np.zeros((1, 1))),
                        (grid, np.zeros(1)),
                    ):
                        try:
                            v = np.ravel(
                                np.asarray(
                                    m.sf(
                                        *[
                                            (
                                                w[0]
                                                if not n.startswith("Beta")
                                                else w[0] / 60
                                            )
                                        ]
                                        + list(w[1:])
                                    ),
                                    float,
                                )
                            )
                            break
                        except Exception:
                            v = None
                    out.append(v if v is not None else "no sf")
                except Exception as ex:
                    out.append(short(ex)[:170])
            signal.alarm(0)
            if any(isinstance(v, str) for v in out):
                one = [v if isinstance(v, str) else "TAKES" for v in out]
                print(
                    n,
                    kind,
                    (
                        "refused by both: " + one[0]
                        if one[0] == one[1]
                        else f"UNLIKE: {one}"
                    ),
                    flush=True,
                )
            else:
                d = float(np.nanmax(np.abs(out[0] - out[1])))
                print(
                    n,
                    kind,
                    "holds" if d < 1e-3 else "DIFFERS",
                    f"{d:.1g}",
                    flush=True,
                )
    for k, v in no.items():
        print("  none:", k, v)

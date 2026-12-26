"""The two forms of the likelihood on ordinary data, for every distribution
and regression: the row less its window, and the unit read from its entry on,
with the switch moved so that every unit that entered late is read so."""

import sys
import warnings
from collections import Counter

import numpy as np
from autograd import grad, hessian

import surpyval as sp
from surpyval.univariate.parametric import _since_entry as se
from surpyval.univariate.parametric.parametric_fitter import ParametricFitter

warnings.simplefilter("ignore")
np.seterr(all="ignore")
rng = np.random.default_rng(int(sys.argv[1]))
H0, S0 = se.HUGE, se.STEEP


def rows(n, k, lo=0.0):
    x = lo + rng.gamma(3.0, 1.5, n) + 0.05
    c = rng.choice([0, 0, 1, -1, 2], n)
    tl = np.where(rng.random(n) < 0.7, lo + (x - lo) * rng.random(n), -np.inf)
    hi = x + rng.exponential(1.0, n) + 0.01
    top = np.where(c == 2, hi, x)
    tr = np.where(
        rng.random(n) < 0.35, top + rng.exponential(1, n) + 0.01, np.inf
    )
    X = np.column_stack([x, top])
    d = sp.SurpyvalData(
        X, c, rng.integers(1, 5, n), t=np.column_stack([tl, tr])
    )
    d.add_covariates(rng.normal(size=(n, k)).round(2))
    return d


def forms(fun, at):
    out = []
    for h, s in ((np.inf, S0), (0.0, -1e-3)):
        se.HUGE, se.STEEP = h, s
        r = []
        for f in (fun, grad(fun), hessian(fun)):
            try:
                r.append(np.asarray(f(at), float))
            except Exception as e:  # noqa: BLE001
                r.append(f"{type(e).__name__}: {str(e)[:90]}")
        out.append(r)
    se.HUGE, se.STEEP = H0, S0
    return out


def compare(name, fun, at, tol=(1e-9, 1e-7, 1e-5)):
    for what, t, a, b in zip(
        ("value", "slope", "second"), tol, *forms(fun, at)
    ):
        if isinstance(a, str) or isinstance(b, str):
            if isinstance(b, str) and not isinstance(a, str):
                note(name, what, "raises", b)
            continue
        if not np.isfinite(a).all():
            continue
        done[what] += 1
        size = max(1.0, np.abs(a).max())
        if not np.isfinite(b).all() or np.abs(a - b).max() > t * size:
            note(
                name,
                what,
                "off",
                (np.round(a, 6).tolist(), np.round(b, 6).tolist()),
            )


done, notes = Counter(), {}


def note(name, what, how, txt):
    notes.setdefault((name, what, how), []).append(txt)


if __name__ == "__main__":
    dists = {
        n: d
        for n, d in vars(sp).items()
        if isinstance(d, ParametricFitter)
        and not getattr(d, "discrete", False)
    }
    print(len(dists), "distributions")
    for name, d in dists.items():
        for rep in range(4):
            data = rows(12, 1)
            try:
                p = np.array(
                    d.fit(
                        np.maximum(data.x[:, 0], 0.1)
                        if d.support[1] != 1
                        else rng.random(12)
                    ).params,
                    float,
                )
            except Exception:  # noqa: BLE001
                continue
            if d.support[1] == 1:
                continue
            for g, f0, hr in (
                (0, 0, 1),
                (-0.4, 0, 1),
                (0, 0.1, 1),
                (0, 0, 1.7),
                (0, 0.1, 0.6),
                (0.03, 0, 1),
            ):
                compare(
                    name + f" gamma={g} f0={f0} hr={hr}",
                    lambda v: d._neg_ll_func(data, *v, g, f0, 1.0, hr=hr),
                    p,
                )
    print(dict(done))
    done.clear()
    kinds = [
        "PH",
        "AFT",
        "PO",
        "AH",
        "ProportionalHazards",
        "AcceleratedFailureTime",
    ]
    for kind in kinds:
        make = getattr(sp, kind, None)
        if make is None:
            continue
        for name, d in dists.items():
            try:
                f = make(d)
                p0 = np.array(d.fit(rng.gamma(3.0, 1.5, 30)).params, float)
            except Exception:  # noqa: BLE001
                continue
            for rep in range(2):
                data = rows(12, 2)
                b = (
                    np.array([0.02, 0.01])
                    if kind == "AH"
                    else np.array([0.2, -0.3])
                )
                compare(
                    f"{kind} {name}",
                    lambda v: f.neg_ll(data, *v),
                    np.r_[p0, b],
                )
        print(kind, dict(done))
        done.clear()
    for k, v in notes.items():
        print(k, len(v), str(v[0])[:300])

"""MixtureModel's likelihood with far units against reference.py in 80 digits"""

import os, sys, warnings
from collections import Counter
import numpy as np

warnings.simplefilter("ignore")
np.seterr(all="ignore")
sys.path.insert(
    0,
    os.path.join(
        os.path.dirname(os.path.abspath(__file__)), "../pymc_late_read"
    ),
)
import reference as R
import surpyval as sp
from surpyval.univariate.parametric.mixture_model import (
    MixtureModel,
    LOG_FLOOR,
)
from autograd import grad

INF = np.inf
rng = np.random.default_rng(616)
U = rng.uniform
E = lambda a, b: float(np.exp(U(np.log(a), np.log(b))))  # noqa: E731
DRAW = {
    "Weibull": lambda: (U(3, 7), E(0.6, 60)),
    "Gumbel": lambda: (U(3, 7), E(0.05, 3)),
    "Gompertz": lambda: (U(0.05, 3), E(1e-6, 0.1)),
    "Normal": lambda: (U(3, 7), E(0.01, 3)),
    "LogNormal": lambda: (U(1, 2), E(0.002, 1)),
}
ORD = [
    (3.0, 3.0, 0, 1, -INF, INF),
    (5.0, 5.0, 1, 2, -INF, INF),
    (4.0, 4.0, 0, 2, 1.0, INF),
    (2.0, 4.5, 2, 1, -INF, INF),
    (3.5, 3.5, -1, 1, -INF, 9.0),
    (3.5, 3.5, 1, 1, 2.0, 8.0),
]
FAR = {
    "none": [],
    "left": [(24.5, 24.5, -1, 3, 24.0, INF)],
    "window left": [(24.5, 24.5, -1, 1, 24.0, 26.0)],
    "exact": [(24.001, 24.001, 0, 1, 24.0, INF)],
    "right": [(24.001, 24.001, 1, 2, 24.0, INF)],
    "between": [(24.001, 24.01, 2, 1, 24.0, INF)],
    "window exact": [(24.001, 24.001, 0, 1, 24.0, 24.02)],
}
C, ex = Counter(), {}
for name, draw in DRAW.items():
    d = getattr(sp, name)
    for far, more in FAR.items():
        for early in (0, 1):
            if early and (not more or name not in ("Normal", "LogNormal")):
                continue
            if early:
                f = (
                    (lambda v: 10 - v)
                    if name == "Normal"
                    else (lambda v: 10 / v if v != INF else 0.0)
                )
                more_ = [
                    (
                        f(b),
                        f(a),
                        -c if c < 2 else c,
                        n,
                        f(tr) if tr != INF else -INF,
                        f(tl),
                    )
                    for a, b, c, n, tl, tr in more
                ]
            else:
                more_ = more
            rows = ORD + more_
            lo, hi, c, n, tl, tr = (np.array(v) for v in zip(*rows))
            m = MixtureModel.fit if False else None
            data = sp.SurpyvalData(
                [[a, b] if k == 2 else a for a, b, k in zip(lo, hi, c)],
                c,
                n,
                t=np.column_stack([tl, tr]),
            )
            try:
                model = MixtureModel.fit(
                    np.array([3.0, 4, 5, 4.5, 3.5, 6]), dist=d, m=2
                )
            except Exception as e:
                print(name, str(e)[:100])
                break
            new = type(model).__new__(type(model))
            new.__dict__.update(model.__dict__)
            new.data = data
            new.dist, new.m = d, 2
            new.__dict__["_truncated"] = True
            for _ in range(25):
                p1, p2, w = draw(), draw(), U(0.05, 0.95)
                want = -float(
                    R.log_lik(name, rows, [p1, p2], weights=[w, 1 - w])
                )
                try:
                    got = float(
                        new.neg_ll_of(np.array([w, 1 - w]), np.array([p1, p2]))
                    )
                except Exception as e:
                    C["error", type(e).__name__, str(e)[:80]] += 1
                    continue
                if want < 9000:
                    G = grad(
                        lambda q: new.neg_ll_of(
                            np.array([w, 1 - w]), q.reshape(2, 2)
                        )
                    )(np.array([*p1, *p2]))
                    ref = [
                        -v
                        for v in R.with_slopes(
                            lambda q: R.log_lik(
                                name,
                                rows,
                                [(q[0], q[1]), (q[2], q[3])],
                                weights=[w, 1 - w],
                            ),
                            [*p1, *p2],
                        )[1:]
                    ]
                    bad = not np.all(
                        np.abs(G - ref) < 1e-4 * max(1, np.abs(ref).max())
                    )
                    C["slopes", "SLOPE OFF" if bad else "slope right"] += 1
                    if bad:
                        ex.setdefault(
                            ("slopes", name, far, early),
                            (p1, p2, w, want, ref, G.tolist()),
                        )
                ok = abs(got - want) <= 1e-7 * max(1, abs(want))
                worst = want > 9000
                k = (
                    name,
                    far,
                    "early" if early else "",
                    (
                        "right"
                        if ok
                        else (
                            "OFF (some row beyond the floor)"
                            if worst
                            else "OFF"
                        )
                    ),
                )
                C[k] += 1
                if not ok and not worst:
                    ex.setdefault(
                        k,
                        (
                            np.round(p1, 4),
                            np.round(p2, 4),
                            round(w, 3),
                            want,
                            got,
                        ),
                    )
tot = Counter()
for k, v in C.items():
    tot[k[-1]] += v
print(dict(tot))
for k, v in ex.items():
    print(C[k], k, v)

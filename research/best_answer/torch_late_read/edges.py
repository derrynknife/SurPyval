"""Two edges: ages so far out that the gamma variable nears the type's largest
number, and a GeneralizedGamma at an age of exp(mu)."""

import numpy as np
import torch

import surpyval as sp
import surpyval.torch as spt

INF = np.inf


def go(name, p, x, c, tl, dt):
    v = [torch.tensor(q, dtype=dt, requires_grad=True) for q in p]
    d = getattr(sp, name)
    t = spt.targets(x=[x], c=[c], tl=[tl], dtype=dt)
    loss = spt.nll(d, t, dict(zip(d.parameter_names, v)), reduction="sum")
    loss.backward()
    return [-loss.item(), *[-q.grad.item() for q in v]]


for dt, top in ((torch.float32, 88.7), (torch.float64, 709.7)):
    for name, side in (
        ("GeneralizedGamma", 1),
        ("GeneralizedGamma", -1),
        ("Gamma", 1),
    ):
        for c, tl in ((1, -INF), (-1, -INF), (1, "half"), (0, -INF)):
            nan, n, first = 0, 0, None
            for f in np.linspace(0.05, 0.999, 200):
                if name == "Gamma":
                    p, x = (2.0, 1.0), float(np.exp(f * top))
                else:
                    Q = 1.3 * side
                    p, x = (1.0, 0.04, Q), float(
                        np.exp(1.0 + 0.04 * f * top / Q)
                    )
                with np.errstate(all="ignore"):
                    r = go(name, p, x, c, x * 0.99 if tl == "half" else tl, dt)
                n += 1
                if not np.isfinite(r).all():
                    nan += 1
                    first = first or (round(f, 3), r)
            print(
                str(dt)[6:],
                name,
                side,
                "c",
                c,
                "tl",
                tl,
                "not finite",
                nan,
                "of",
                n,
                first or "",
            )
print("GeneralizedGamma at x = exp(mu); slope in mu")
for Q in (0.0, 0.05, -0.09, 0.2, 1.0):
    for c in (1, -1):
        r = [
            go("GeneralizedGamma", (0.0, 0.5, Q), x, c, -INF, torch.float64)[1]
            for x in (1 - 1e-6, 1.0, 1 + 1e-6)
        ]
        print(
            "Q",
            Q,
            "c",
            c,
            "just below, at, just above",
            np.round(r, 5).tolist(),
        )

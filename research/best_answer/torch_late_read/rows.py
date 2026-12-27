"""surpyval.torch.nll row by row, value and slopes: python rows.py OUT
(run in each tree); the reference is ../pymc_late_read/reference.py."""

import pickle, sys, warnings
import numpy as np

warnings.simplefilter("ignore")
import torch
import surpyval as sp
import surpyval.torch as spt

INF = np.inf
rng = np.random.default_rng(88)
U = rng.uniform
E = lambda a, b: float(np.exp(U(np.log(a), np.log(b))))  # noqa: E731
P = {
    "Gamma": lambda: (E(0.2, 3000), E(0.01, 100)),
    "GeneralizedGamma": lambda: (
        U(0, 3),
        E(0.03, 1.5),
        rng.choice(
            [
                0.0,
                1e-4,
                -1e-3,
                0.05,
                -0.09,
                0.11,
                -0.2,
                0.5,
                -0.7,
                1.0,
                -1.3,
                2.0,
            ]
        ),
    ),
    "Weibull": lambda: (E(1, 30), E(0.5, 60)),
    "Gumbel": lambda: (U(3, 20), E(0.02, 3)),
    "Gompertz": lambda: (U(0.05, 3), E(1e-6, 0.1)),
    "Normal": lambda: (U(3, 20), E(0.02, 3)),
    "LogNormal": lambda: (U(0, 3), E(0.02, 1.5)),
    "Logistic": lambda: (U(3, 20), E(0.02, 3)),
    "LogLogistic": lambda: (E(1, 30), E(0.5, 60)),
    "InverseGaussian": lambda: (E(1, 30), E(0.5, 500)),
    "BirnbaumSaunders": lambda: (E(0.03, 2), E(1, 30)),
    "Exponential": lambda: (E(0.01, 10),),
    "Rayleigh": lambda: (E(0.5, 30),),
}


def centre(name, p):
    if name == "Gamma":
        return p[0] / p[1]
    if name in ("GeneralizedGamma", "LogNormal"):
        return float(np.exp(p[0]))
    if name == "Gompertz":
        return np.log1p(0.7 * p[0] / p[1]) / p[0]
    if name == "Exponential":
        return 1 / p[0]
    if name == "BirnbaumSaunders":
        return p[1]
    return p[0]


def row(name, p):
    m = centre(name, p) * (1.0 if rng.random() < 0.4 else E(0.02, 40))
    k = rng.integers(0, 9)
    if rng.random() < 0.05 and name == "Gamma" and p[0] > 1:
        m = (p[0] - 1) / p[1]
    a, b, d = m, m * (1 + E(1e-3, 3)), m * 1.7
    return [
        (m, m, 0, -INF, INF),
        (m, INF, 1, -INF, INF),
        (-INF, m, -1, -INF, INF),
        (a, b, 2, -INF, INF),
        (b, INF, 1, a, INF),
        (b, b, 0, a, INF),
        (a, b, -1, a, INF),
        (b, b, 0, a, 1.3 * b),
        (-INF, a, -1, -INF, d),
    ][k]


def main():
    out = {}
    for name, draw in P.items():
        n = {"Gamma": 1500, "GeneralizedGamma": 1200}.get(name, 250)
        ps = [draw() for _ in range(n)]
        rows = [row(name, p) for p in ps]
        dist = getattr(sp, name)
        for dtype in (torch.float64, torch.float32):
            xl, xr, c, tl, tr = (np.array(v, float) for v in zip(*rows))
            t = spt.targets(
                x=(
                    np.column_stack(
                        [np.where(c == -1, xr, xl), np.where(c == 1, xl, xr)]
                    ).tolist()
                    if False
                    else [
                        [a, b] if k == 2 else b if k == -1 else a
                        for a, b, k in zip(xl, xr, c)
                    ]
                ),
                c=c.astype(int).tolist(),
                tl=tl.tolist(),
                tr=tr.tolist(),
                dtype=dtype,
            )
            v = [
                torch.tensor(
                    [p[j] for p in ps], dtype=dtype, requires_grad=True
                )
                for j in range(len(ps[0]))
            ]
            each = spt.nll(
                dist, t, dict(zip(dist.parameter_names, v)), reduction="none"
            )
            each.sum().backward()
            out[name, str(dtype)[6:]] = (
                rows,
                ps,
                np.column_stack(
                    [-each.detach().numpy(), *[-q.grad.numpy() for q in v]]
                ).astype(float),
            )
    pickle.dump(out, open(sys.argv[1], "wb"))


if __name__ == "__main__":
    main()

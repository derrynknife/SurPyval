import numpy as np

np.seterr(all="ignore")
from surpyval.univariate.regression.frailty._other_variance_proof import (
    _Family,
)


def simp(D, H, t):
    s = np.sqrt(t)
    v = np.linspace(-12 * s - 5, min(12 * s, 9) + 5, 400001)
    y = D * v - H * np.exp(v) - v * v / 2 / t
    m = y.max()
    w = np.ones(v.size)
    w[1:-1:2] = 4
    w[2:-1:2] = 2
    return (
        m
        + np.log(w @ np.exp(y - m) * (v[1] - v[0]) / 3)
        - 0.5 * np.log(2 * np.pi * t)
    )


for D, H, t in (
    (0.0, 1.98, 2796.87),
    (0.0, 1.98, 300.0),
    (3.0, 0.01, 2900.0),
    (1.0, 5.0, 1e5),
    (0.0, 1e-3, 1e4),
):
    print(
        D,
        H,
        t,
        _Family("lognormal", np.array([D])).groups(np.array([H]), 1 / t)[0][0]
        - simp(D, H, t),
    )

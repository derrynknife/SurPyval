"""How far the package's rows are from the likelihood, beside what the proof
allows for: ``1e-13 (1 + |row|) (1 + 1e-3/d)``, ``d`` the distance to the
nearest side of the square, times ``1 + theta/30`` or ``1/sqrt(1 - rho^2)``.
Prints the largest share of the allowance used,
which has to stay below 1.

    python check_rounding.py FAMILY SEED COUNT
"""

import sys

import numpy as np
from check_proof import Uniform, exact

import surpyval.multivariate as smv
from surpyval.multivariate.parametric.copula import _proof
from surpyval.multivariate.parametric.data import MultivariateSurpyvalData


def main(name, seed, count):
    rng = np.random.default_rng(seed)
    F = getattr(smv, name)
    codes = [(0, 0), (0, 1), (0, -1), (1, 0), (1, 1), (-1, -1), (-1, 1)]
    if name == "Gaussian":
        codes = codes[:4]
    worst = {}
    for _ in range(count):
        near = 10 ** rng.uniform(-9, -0.4, 2)
        x = np.where(rng.random(2) < 0.5, near, 1 - near)
        if rng.random() < 0.3:
            x[1] = x[0] * (1 + rng.normal() * 1e-3)
        c = codes[rng.integers(len(codes))]
        size = 10 ** rng.uniform(-9, 2.3)
        t = {
            "AMH": np.tanh(rng.normal() * 3),
            "Gaussian": np.tanh(rng.normal() * 4),
            "Frank": size * rng.choice([-1, 1]),
        }.get(name, size + (name != "Clayton"))
        data = MultivariateSurpyvalData(x[None, :], c=np.array([c]))
        dims = [F._prepare_dim(Uniform(), *data.dimension(d)) for d in (0, 1)]
        P = _proof.Problem(F, dims, np.ones(1))
        with np.errstate(all="ignore"):
            got = float(F._rows_loglik([t], dims)[0])
        if not got > _proof._FLOOR:
            continue
        u, v = float(dims[0]["u"][0]), float(dims[1]["u"][0])
        off = abs(float(exact(name, *c, u, v, float(t)) - got))
        at = np.arctanh(t) if name == "Gaussian" else t
        allowed = P.strain(at) * P.rounding[0] * (1 + abs(got))
        share = off / float(allowed)
        if share > worst.get(c, (0,))[0]:
            worst[c] = (share, u, v, float(t), off)
    for c, w in sorted(worst.items(), key=lambda w: -w[1][0])[:3]:
        print(
            name, seed, c, "share %.2g at u=%.4g v=%.4g t=%.6g (off %.1g)" % w
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

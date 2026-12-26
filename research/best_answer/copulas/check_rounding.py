"""How far the package's rows are from the likelihood, beside what the proof
allows for: ``1e-13 (1 + |row|) (1 + 1e-3/d)``, ``d`` the distance to the
nearest side of the square, over the widths of its intervals, times ``1 + theta/30`` or ``1/sqrt(1 - rho^2)``.
Prints the largest share of the allowance used,
which has to stay below 1.

    python check_rounding.py FAMILY SEED COUNT [intervals] [90|180|270]

With an angle, the rows are a rotated copula's: the exact ones are taken at
``1 - u`` without its rounding.
"""

import sys

import mpmath as mp
import numpy as np
from check_proof import Uniform, exact

import surpyval.multivariate as smv
from surpyval.multivariate.parametric.copula import _proof
from surpyval.multivariate.parametric.data import MultivariateSurpyvalData


def main(name, seed, count, intervals=False, angle=0):
    rng = np.random.default_rng(seed)
    F = getattr(smv, name)
    if angle:
        F = F.rotated(angle)
    turns = (angle in (90, 180), angle in (180, 270))
    codes = [(0, 0), (0, 1), (0, -1), (1, 0), (0, 2), (2, 0)]
    codes += [(1, 1), (-1, -1), (-1, 1), (2, 1), (-1, 2), (2, 2)]
    if name == "Gaussian":
        codes = codes[:6]
    if intervals:
        codes = [c for c in codes if 2 in c]
    worst = {}
    for _ in range(count):
        near = 10 ** rng.uniform(-9, -0.4, 2)
        x = np.where(rng.random(2) < 0.5, near, 1 - near)
        if rng.random() < 0.3:
            x[1] = min(x[0] * (1 + rng.normal() * 1e-3), 1 - 1e-9)
        c = codes[rng.integers(len(codes))]
        size = 10 ** rng.uniform(-9, 2.3)
        t = {
            "AMH": np.tanh(rng.normal() * 3),
            "Gaussian": np.tanh(rng.normal() * 4),
            "Frank": size * rng.choice([-1, 1]),
        }.get(name, size + (name != "Clayton"))
        wide = np.array(c) == 2
        up = np.where(wide, x + (1 - x) * 10 ** rng.uniform(-4, -0.3, 2), x)
        data = MultivariateSurpyvalData(
            x[None, :], c=np.array([c]), xl=x[None, :], xr=up[None, :]
        )
        dims = [F._prepare_dim(Uniform(), *data.dimension(d)) for d in (0, 1)]
        P = _proof.Problem(F, dims, np.ones(1))
        with np.errstate(all="ignore"):
            known = np.ones(1, dtype=bool)
            got = float(F._rows_loglik([t], dims, known)[0])
        if not known[0] or got < -300:
            continue
        u, v = (
            (
                (float(d["ulo"][0]), float(d["uhi"][0]))
                if d["c"][0] == 2
                else float(d["u"][0])
            )
            for d in dims
        )
        ends, seen = [], []
        for w, code, turn in zip((u, v), c, turns):
            if turn:
                w = (
                    (1 - mp.mpf(w[1]), 1 - mp.mpf(w[0]))
                    if code == 2
                    else 1 - mp.mpf(w)
                )
                code = code if code == 2 else -code
            ends.append(w)
            seen.append(code)
        off = abs(float(exact(name, *seen, *ends, float(t)) - got))
        at = np.arctanh(t) if name == "Gaussian" else t
        with np.errstate(all="ignore"):
            allowed = P.value(at)[1]
            if name == "Frank" and t < 0:
                allowed = _proof.Problem(F, dims, np.ones(1), True).value(-t)[
                    1
                ]
        share = off / float(allowed)
        if share > worst.get(c, (0,))[0]:
            worst[c] = (share, u, v, float(t), off)
    for c, w in sorted(worst.items(), key=lambda w: -w[1][0])[:3]:
        print(name, seed, c, "share %.2g at u=%s v=%s t=%.6g (off %.1g)" % w)


if __name__ == "__main__":
    rest = sys.argv[4:]
    main(
        *(sys.argv[1], int(sys.argv[2]), int(sys.argv[3])),
        "intervals" in rest,
        next((int(a) for a in rest if a.isdigit()), 0),
    )

"""The rounding allowance where it is tightest: rows next to a corner, each
moved to use more of the allowance for as long as that works (the second
reader's way; random rows alone, ``check_rounding.py``, are far from the
worst). Prints the largest share used, which has to stay below 1.

    python climb_rounding.py FAMILY ANGLE SEED STARTS
"""

import sys

import mpmath as mp
import numpy as np
from check_proof import exact

import surpyval.multivariate as smv
from surpyval.multivariate.parametric.copula import _proof

CODES = [(0, 0), (0, 1), (0, -1), (1, 1), (-1, -1), (-1, 1)]


def share(F, name, turns, c, u, v, t):
    dims = [
        {
            "c": np.array([code]),
            "u": np.array([w]),
            "ulo": np.array([w]),
            "uhi": np.array([w]),
            "ul": np.zeros(1),
            "ur": np.ones(1),
            "logf": np.zeros(1),
            "has_trunc": False,
        }
        for code, w in zip(c, (u, v))
    ]
    P = _proof.Problem(F, dims, np.ones(1))
    with np.errstate(all="ignore"):
        got, allowed = P.value(t)
    if not -300 < got < np.inf:
        return 0.0
    ends = [1 - mp.mpf(w) if s else w for w, s in zip((u, v), turns)]
    seen = [-code if s else code for code, s in zip(c, turns)]
    return float(abs(exact(name, *seen, *ends, float(t)) - got)) / allowed


def main(name, angle, seed, starts):
    rng = np.random.default_rng(seed)
    F = getattr(smv, name)
    F = F.rotated(angle) if angle else F
    turns = (angle in (90, 180), angle in (180, 270))
    for c in CODES:
        worst = (0.0,)
        for _ in range(starts):
            z = np.log(10) * rng.uniform(-9.9, -1, 2)
            if rng.random() < 0.7:
                z[1] = z[0] + 0.1 * rng.normal()
            flip = rng.random(2) < 0.5
            if rng.random() < 0.7:
                flip[1] = flip[0] ^ (turns[0] ^ turns[1])
            s = rng.uniform(np.log(0.1), np.log(400))
            here = (0.0,)
            step = 0.3
            for _ in range(40):
                zz = np.minimum(z + step * rng.normal(size=2), -0.1)
                zz = np.maximum(zz, np.log(1e-10))
                ss = min(s + step * rng.normal(), np.log(400))
                u, v = np.where(flip, -np.expm1(zz), np.exp(zz))
                t = float(np.exp(ss)) + (name in ("Gumbel", "Joe"))
                if name == "AMH":
                    t = float(-np.expm1(-np.exp(ss) / 10))
                found = share(F, name, turns, c, float(u), float(v), t)
                if found > here[0]:
                    here, z, s = (found, float(u), float(v), t), zz, ss
                else:
                    step *= 0.95
            worst = max(worst, here)
        print(name, angle, c, "%.2g" % worst[0], worst[1:], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *(int(a) for a in sys.argv[2:]))

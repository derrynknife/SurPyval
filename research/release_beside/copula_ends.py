"""How often a one-parameter copula's fit stops below another peak of its
likelihood: each fit beside the likelihood on a grid of the parameter, at the
margins the fit used.

    PYTHONPATH=<checkout> python copula_ends.py FAMILY [SEEDS]
"""

import sys

import numpy as np
from other import Draw, pairs

import surpyval as sp
from surpyval import multivariate as mv
from surpyval.utils.warnings import ignoring_warnings

GRIDS = {
    "AMH": np.r_[np.linspace(-1, 1, 201), 0.9999, 0.999999],
    "Clayton": np.r_[1e-9, np.geomspace(1e-3, 60, 200)],
    "Gumbel": 1 + np.r_[0, np.geomspace(1e-3, 40, 200)],
    "Joe": 1 + np.r_[0, np.geomspace(1e-3, 60, 200)],
    "Frank": np.r_[-np.geomspace(90, 1e-3, 100), np.geomspace(1e-3, 90, 100)],
    "Gaussian": np.tanh(np.linspace(-4, 4, 201)),
}


def main(family, seeds):
    model = getattr(mv, family)
    fits, lower = 0, []
    for kind in ("", "c", "i", "ct"):
        for seed in range(seeds):
            d = pairs(Draw(family + kind, seed), kind=kind)
            with ignoring_warnings(), np.errstate(all="ignore"):
                try:
                    m = model.fit(**d, margins=[sp.Weibull] * 2)
                except ValueError:
                    continue
                dims = [
                    m.copula._prepare_dim(m.margins[k], *m.data.dimension(k))
                    for k in (0, 1)
                ]
                on = [model.neg_ll([t], dims, m.data.n) for t in GRIDS[family]]
            fits += 1
            best = int(np.nanargmin(on))
            if m.neg_ll() - on[best] > 1e-3:
                told = m.maximum in ("unverified", "no finite maximum")
                lower.append(
                    (
                        kind,
                        seed,
                        len(d["x"]),
                        round(float(m.params[0]), 4),
                        round(float(GRIDS[family][best]), 4),
                        round(float(m.neg_ll() - on[best]), 4),
                        m.maximum,
                        told,
                    )
                )
    print(f"{family}: {fits} fits, {len(lower)} below another point")
    for row in lower:
        print("  ", *row)


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 100)

"""How far a joint fit's computed log-likelihood is from one on a finer grid
over the paths: what a claim about the likelihood itself has to allow for.

Each data set is fitted, and the likelihood worked out with 7 points a
parameter (the fit's grid) and with 25 and 35, at the fit and with the marker's
effect set to larger values, the rest as fitted. Seed fixed first."""

import warnings

import numpy as np

import surpyval as sp
from surpyval.univariate.joint._likelihood import (
    neg_ll_at,
    nodes_at,
    settled_nodes,
)


def items(n, noise, every, seed=1):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(1, 0.5, n), rng.normal(0.5, 0.15, n)
    x = np.minimum(8 * rng.weibull(1.8, n) * np.exp(-0.5 * a) + 0.3, 6.0)
    c = (x == 6.0).astype(int)
    markers = [
        {
            t: a[i] + b[i] * t + rng.normal(0, noise)
            for t in np.arange(0, x[i], every)
        }
        for i in range(n)
    ]
    return {"x": x, "c": c, "markers": markers}


for name in ("WeibullJointPH", "WeibullJointAFT"):
    for n, noise, every in ((30, 0.1, 0.5), (30, 0.5, 1.0), (200, 0.5, 2.0)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = getattr(sp, name).fit(**items(n, noise, every))
        lik, arrays = model._likelihood_model(), model._fit_data.arrays
        theta = model._theta()
        fitted = float(theta["zeta"][0])
        for zeta in (fitted, 1.0, 3.0):
            at = dict(theta, zeta=np.array([zeta]))
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore")
                _, found, placed = settled_nodes(
                    at, lik, arrays, (None, None), True
                )
                here = float(neg_ll_at(at, lik, arrays, placed))
                split = lik.split(placed.finer)
                fine = [
                    float(
                        neg_ll_at(
                            at,
                            split,
                            arrays,
                            nodes_at(at, split, arrays, found, points),
                        )
                    )
                    for points in (7, 25, 35)
                ]
            print(
                f"{name[7:]:9s} n={n:3d} noise={noise} effect={zeta:5.2f}"
                f" -ll={here:9.3f}  7 less 35 points {fine[0] - fine[2]:8.1e}"
                f"  25 less 35 {fine[1] - fine[2]:8.1e}"
                f"  ages {placed.error:.0e}"
            )

"""Data with late entry on which there is no most likely distribution: how
often, and how far the curve that is returned is from the truth, beside the
curves on samples that have one. Error: the mean distance from the true
survival over its deciles, given survival to the earliest entry."""

import collections
import warnings

import numpy as np

import surpyval as sp

warnings.simplefilter("ignore")
rows = collections.defaultdict(list)
for kind in ("late entry", "late entry, any censoring"):
    for N in (10, 30, 100):
        for seed in range(150):
            rng = np.random.default_rng([seed, N])
            life = 10 * rng.weibull(1.5, 20 * N)
            tl = rng.uniform(0, 8, 20 * N)
            seen = np.flatnonzero(life > tl)[:N]
            x, tl, c = life[seen], tl[seen], np.zeros(N, int)
            xl, xr = x.copy(), x.copy()
            if "any" in kind:
                u = rng.random(N)
                left = u < 0.1
                xl[left] = xr[left] = x[left] * 1.2
                c[left] = -1
                mid = (u > 0.1) & (u < 0.3)
                xl[mid] = np.maximum(np.floor(x[mid]), tl[mid])
                xr[mid], c[mid] = np.floor(x[mid]) + 1, 2
                right = u > 0.8
                c[right] = 1
                xl[right] = xr[right] = tl[right] + 0.7 * (x - tl)[right]
            model = sp.Turnbull.fit(
                xl=xl, xr=xr, c=c, tl=tl, turnbull_estimator="Kaplan-Meier"
            )
            start = tl.min()
            at = 10 * (-np.log(np.arange(0.9, 0.05, -0.1))) ** (1 / 1.5)
            at = at[at > start]
            true = np.exp(-((at / 10) ** 1.5) + (start / 10) ** 1.5)
            curve = np.where(at > model.x[-1], model.R[-1], 0.0)
            inside = at <= model.x[-1]
            curve[inside] = model.sf(at[inside])
            none = model.maximum == "no finite maximum"
            rows[kind, N, none].append(np.mean(np.abs(curve - true)))
for key, errors in sorted(rows.items()):
    print(
        *key[:2],
        "none" if key[2] else "one",
        len(errors),
        f"median error {np.median(errors):.2f}",
        f"nine in ten below {np.quantile(errors, 0.9):.2f}",
    )

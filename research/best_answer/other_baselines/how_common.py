"""How often ordinary data give a proportional hazards likelihood proven to
have no upper limit (Theorem 11), and how often a maximum (Theorem 12).
LogLogistic-like lives; effects of the covariates of 0.7 in the log hazard."""

import sys, time
import numpy as np
from surpyval.univariate.regression._baseline_cover import Problem
from surpyval.univariate.regression._baseline_exists import data_say


def count(rng, n, p, running, extreme, law, reps):
    said = {False: 0, True: 0, None: 0}
    spent = 0.0
    for _ in range(reps):
        Z = rng.standard_normal((n, p))
        y = 0.5 * np.log(rng.exponential(size=n) * np.exp(-0.7 * Z.sum(1)))
        kind = (rng.random(n) < running).astype(int)
        if extreme:  # the first failure has the largest first covariate
            i = np.flatnonzero(kind == 0)[np.argmin(y[kind == 0])]
            j = np.argmax(Z[:, 0])
            Z[[i, j], 0] = Z[[j, i], 0]
        P = Problem("hazard", law, y, Z, kind, np.ones(n))
        t = time.time()
        said[data_say(P, law).exists] += 1
        spent += time.time() - t
    return said, 1000 * spent / reps


if __name__ == "__main__":
    rng = np.random.default_rng([20261226, 11])
    for law in ("logistic", "normal"):
        for n in (8, 25, 50, 80):
            for p in (1, 2):
                for extreme in (False, True):
                    said, ms = count(
                        rng, n, p, 0.3, extreme, law, int(sys.argv[1])
                    )
                    print(
                        law,
                        n,
                        "rows",
                        p,
                        "covariates",
                        (
                            "first failure at the extreme"
                            if extreme
                            else "as it comes"
                        ),
                        "none",
                        said[False],
                        "yes",
                        said[True],
                        "open",
                        said[None],
                        "%.0f ms" % ms,
                        flush=True,
                    )

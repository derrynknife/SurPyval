"""How many ordinary samples are settled, and what that costs.

Pairs drawn from the family itself with Weibull margins, fitted; then with
each series also censored on the right at a random time (about a third of the
values). Prints the share proven and the time of the proof over that of the
whole fit (margins included; medians, one thread).

    python share.py FAMILY ROWS SAMPLES
"""

import sys
import time
import warnings

import numpy as np

import surpyval as surv
import surpyval.multivariate as smv
from surpyval.multivariate.parametric.copula import _proof

warnings.simplefilter("ignore")
LOW_HIGH = {
    "Clayton": (0.5, 4),
    "Gumbel": (1.2, 4),
    "Joe": (1.2, 4),
    "Frank": (-8, 8),
    "AMH": (-0.9, 0.9),
    "Gaussian": (-0.8, 0.8),
}


def main(name, rows, samples):
    F = getattr(smv, name)
    W = surv.Weibull
    m = [W.from_params([10, 2]), W.from_params([20, 3])]
    for cens in (False, True):
        rng = np.random.default_rng(rows)
        ok, ratio, peak = 0, [], 0
        for _ in range(samples):
            theta = rng.uniform(*LOW_HIGH[name])
            x = np.asarray(
                F.from_params([theta], m).random(
                    rows, random_state=int(rng.integers(2**31))
                )
            )
            c = None
            if cens:
                stop = rng.uniform(4, 40, x.shape)
                c = (x > stop).astype(int)
                x = np.minimum(x, stop)
            began = time.perf_counter()
            model = F.fit(x, c=c, margins=[W, W])
            fit = time.perf_counter() - began
            dims = [
                F._prepare_dim(model.margins[d], *model.data.dimension(d))
                for d in (0, 1)
            ]
            took = []
            for _ in range(2):
                began = time.perf_counter()
                p = _proof.prove(F, dims, model.data.n, model.params[0])
                took.append(time.perf_counter() - began)
            ok += p.short_by is not None
            peak += abs(p.theta - model.params[0]) > 0.02
            ratio.append(min(took) / fit)
        print(
            f"{name:9s} rows {rows:5d} {'censored' if cens else 'observed'} "
            f"proven {ok}/{samples}, moved {peak}, time/fit "
            f"{np.median(ratio):.2f} (most {max(ratio):.2f})"
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]), int(sys.argv[3]))

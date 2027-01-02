"""How many ordinary samples of three or more series are settled at a fit and
on request, and what each costs over the whole fit's time (medians, one
thread): as ``share.py``, for ``_proof_nd``.

    python share_nd.py FAMILY SERIES ROWS SAMPLES
"""

import sys
import time
import warnings

import numpy as np

import surpyval as surv
import surpyval.multivariate as smv
from surpyval.multivariate.parametric.copula import _proof_nd

warnings.simplefilter("ignore")
np.seterr(all="ignore")
LOW_HIGH = {
    "Clayton": (0.5, 4),
    "Gumbel": (1.2, 4),
    "Joe": (1.2, 4),
    "Frank": (0.5, 8),
}


def main(name, series, rows, samples):
    F = getattr(smv, name)
    W = surv.Weibull
    m = [W.from_params([10 * (d + 1), 2]) for d in range(series)]
    for kind in ("observed", "censored"):
        rng = np.random.default_rng(rows)
        found = {_proof_nd.AT_A_FIT: [], _proof_nd.ON_REQUEST: []}
        for _ in range(samples):
            theta = rng.uniform(*LOW_HIGH[name])
            x = np.asarray(
                F.from_params([theta], m).random(
                    rows, random_state=int(rng.integers(2**31))
                )
            )
            c = None
            if kind == "censored":
                # (about a third of the values, at a time for each unit)
                stop = rng.uniform(4, 25 * series, (rows, 1))
                c = (x > stop).astype(int)
                x = np.minimum(x, stop)
            began = time.perf_counter()
            model = F.fit(x, c=c, margins=[W] * series)
            fit = time.perf_counter() - began
            dims = model.copula._prepared(model.margins, model.data)
            for times, out in found.items():
                began = time.perf_counter()
                p = _proof_nd.prove(
                    model.copula,
                    dims,
                    model.data.n,
                    model.params[0],
                    times=times,
                )
                took = time.perf_counter() - began
                out.append((p.short_by is not None, took / fit, took))
        text = f"{name:8s} {series} series, {rows:5d} rows {kind}:"
        for label, out in zip(("at a fit", "on request"), found.values()):
            ok, ratio, took = zip(*out)
            text += (
                f"  {label} {sum(ok)}/{samples}, time/fit "
                f"{np.median(ratio):.2f} (most {max(ratio):.2f}, "
                f"{max(took):.1f} s)"
            )
        print(text, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], *map(int, sys.argv[2:]))

"""Whether the error of the integral over the paths reaches a joint fit's
estimates: items whose hazard does follow a marker, strongly, read with noise,
fitted with the 7 points a parameter that a fit uses and again with 21. Seeds
fixed first. ``python integral_in_estimates.py EFFECT``."""

import sys
import warnings

import numpy as np

import surpyval as sp
from surpyval.univariate.joint import _likelihood


def items(n, effect, noise, every, seed):
    rng = np.random.default_rng(seed)
    a, b = rng.normal(0, 1.0, n), rng.normal(0.3, 0.15, n)
    t = np.linspace(0.0, 8.0, 4001)[1:]
    x = np.empty(n)
    for i in range(n):
        h = 1.5 * t**0.5 * 0.03 * np.exp(effect * (a[i] + b[i] * t))
        H = np.cumsum(h) * (t[1] - t[0])
        k = np.searchsorted(H, rng.exponential())
        x[i] = t[min(k, len(t) - 1)]
    c = (x >= 8.0).astype(int)
    x = np.maximum(x, 0.05)
    markers = [
        {
            float(s): float(a[i] + b[i] * s + rng.normal(0, noise))
            for s in np.arange(0, x[i], every)
        }
        for i in range(n)
    ]
    return {"x": x, "c": c, "markers": markers}


if __name__ == "__main__":
    effect = float(sys.argv[1])
    for name in ("WeibullJointPH", "WeibullJointAFT"):
        for noise in (0.5, 1.0):
            data = items(60, effect, noise, 1.0, 1)
            out = []
            for points in (7, 21):
                _likelihood.GH_FIT = points
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    try:
                        model = getattr(sp, name).fit(**data)
                    except ValueError as error:
                        print(name, noise, points, str(error)[:90])
                        break
                out.append(model)
                print(
                    f"{name[7:]:9s} effect={effect} noise={noise} "
                    f"{points:2d} points: -ll {model.neg_ll():10.5f} "
                    f"{model.maximum:12s}",
                    np.array2string(np.asarray(model.params), precision=4),
                    [str(w.message)[:60] for w in caught],
                    flush=True,
                )
            _likelihood.GH_FIT = 7
            if len(out) == 2:
                with np.errstate(all="ignore"):
                    off = (out[0].params - out[1].params) / (
                        out[1].standard_errors()
                    )
                print("   off by, in standard errors:", np.round(off, 4))

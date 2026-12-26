"""Is the log-likelihood one-peaked?

For each family, samples of rows observed in both series whose
log-likelihood has two peaks. Two peaks rule out concavity in
*every* coordinate, as a change of coordinate keeps their number. What is
found is checked in 60 digits.

    python peaks.py FAMILY SEED
"""

import sys

import mpmath as mp
import numpy as np
from likelihoods import row

import surpyval.multivariate as smv


def grid(name):
    if name in ("AMH", "Gaussian"):
        s = np.tanh(np.linspace(-4, 4, 161))
        return np.r_[-1, s, 1] if name == "AMH" else s
    g = np.geomspace(1e-3, 200, 150)
    if name == "Frank":
        return np.r_[-g[::-1], g]
    return (name != "Clayton") + np.r_[1e-9, g]


def main(name, seed):
    rng = np.random.default_rng(seed)
    F, T = getattr(smv, name), grid(name)

    # Two peaks
    found = tried = 0
    shown = None
    for _ in range(6000):
        n = int(rng.integers(2, 7))
        z = rng.normal(size=(2, n)) * rng.choice([0.5, 1.5, 3])
        if rng.random() < 0.5:
            z[1] = z[0] * rng.choice([-1, 1], n) + 0.1 * z[1]
        u, v = np.round(1 / (1 + np.exp(-z)), 3).clip(0.001, 0.999)
        w = rng.integers(1, 6, n)
        with np.errstate(all="ignore"):
            f = np.array([w @ np.log(F.pdf(u, v, t)) for t in T])
        tried += 1
        if not np.isfinite(f).all():
            continue
        up = np.diff(f) > 0
        peaks = np.flatnonzero(np.r_[True, up] & np.r_[~up, True])
        if len(peaks) < 2:
            continue
        valley = [f[i : j + 1].min() for i, j in zip(peaks, peaks[1:])]
        deep = max(
            min(f[i], f[j]) - m for i, j, m in zip(peaks, peaks[1:], valley)
        )
        if deep < 1e-4:
            continue
        found += 1
        if shown is None or (deep > shown[0] and n <= len(shown[1])):
            shown = (deep, u, v, w, T[peaks], n)
    print(f"{name}: two peaks in {found} of {tried} random samples")
    if shown:
        deep, u, v, w, at, _ = shown
        L = [
            mp.nstr(
                sum(
                    int(k) * row(name, 0, 0, a, b, t)
                    for a, b, k in zip(u, v, w)
                ),
                8,
            )
            for t in at
        ]
        print("  u", u.tolist(), "v", v.tolist(), "n", w.tolist())
        print(
            "  peaks near",
            at.round(3).tolist(),
            "L there",
            L,
            f"valley {deep:.3g} below the lower",
        )


if __name__ == "__main__":
    main(sys.argv[1], int(sys.argv[2]))

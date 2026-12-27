"""How often the log-likelihood of a gamma frailty has two peaks in the
variance, one at 0 and one above it, on 50 to 500 units.

For each sample the profile over the variance is worked out at 40 values with
the package's proven solver (Weibull) and followed from each top of that grid.
The seeds, sizes and laws were fixed before the first run.

    python two_peaks.py START STOP
"""

import sys
import warnings

import numpy as np

from surpyval import WeibullFrailty
from surpyval.univariate.regression.frailty import _on_request, _variance_proof
from surpyval.utils.no_maximum import NoFiniteMaximumError

DESIGNS = [
    (N, size, theta)
    for N in (50, 100, 200, 500)
    for size in (2, 5, 10)
    for theta in (0.0, 0.1, 0.5)
]
GRID = np.geomspace(1e-3, 30.0, 40)


def sample(N, size, theta, seed):
    rng = np.random.default_rng([2026122601, N, size, int(10 * theta), seed])
    G = N // size
    g = np.repeat(np.arange(G), size)
    u = rng.gamma(1 / theta, theta, G)[g] if theta else 1.0
    Z = rng.normal(size=(G * size, 1))
    x = 10 * (rng.exponential(1, g.size) / (u * np.exp(0.5 * Z[:, 0]))) ** 0.5
    end = np.quantile(x, 0.7)
    return np.minimum(x, end), Z, (x > end).astype(int), g


def peaks(model):
    """The profile less its value at 0, at the grid, and its two peaks."""
    layout = _on_request._layout_of(model)
    A, phi = layout.atoms, layout.to_phi()
    none = _variance_proof.without(A, phi)
    nu = 1 / GRID
    start = np.repeat(none.phi, nu.size, axis=0)
    start[:, A.levels] -= np.log(nu)[:, None]
    solved = A.solve(start, A.D[None, :] + nu[:, None])
    value = solved.value + _variance_proof._rising(A.D, nu) - none.value[0]
    slope = _variance_proof._Slope(A, none.phi[0], none.S[0], 0.0).at
    k = int(np.argmax(value))
    inside = 0 < k < GRID.size - 1 and value[k] > value[:k].min()
    # A peak at 0 needs a slope below 0 there; one above it a top after a dip
    return slope < 0 and inside, value[k]


def main(start, stop):
    warnings.simplefilter("ignore")
    for N, size, theta in DESIGNS:
        both, above, tried, apart = 0, 0, 0, []
        for seed in range(start, stop):
            x, Z, c, g = sample(N, size, theta, seed)
            try:
                model = WeibullFrailty.fit(x, Z=Z, c=c, groups=g)
            except NoFiniteMaximumError:
                continue
            tried += 1
            two, height = peaks(model)
            both += two
            above += two and height > 0
            if two:
                apart.append(round(float(height), 4))
        print(N, size, theta, tried, both, above, apart[:6], flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))

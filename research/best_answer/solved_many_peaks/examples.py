"""The table of the page."""

import warnings

from samples import THREE, data, scales

import surpyval as sp
from surpyval.univariate.parametric.fitters._solved_peaks import solve

warnings.simplefilter("ignore")
for name, rows in (
    ("the counting page's Theorem 7, 200 units", THREE),
    ("the same, every count times 100", [(*r[:4], 100 * r[4]) for r in THREE]),
    ("Theorem 8, K = 3, rho = 40, N = 2000", scales(3, 40, 2000)),
    ("K = 5, rho = 40, N = 5000", scales(5, 40, 5000)),
    ("K = 7, rho = 20, N = 9000", scales(7, 20, 9000)),
):
    got = solve(sp.Weibull, data(rows))
    best = got.best[0]
    print(
        f"{name}: shape {best.params[1]:.8g}, off by {best.off:.1e} in "
        f"b = {best.b:.6g}, value {best.log_likelihood:.9f}, looks "
        f"{got.looks}, rounds {got.rounds}, gap "
        f"{got.gap:.1e}, one peak there: {best.one}"
    )

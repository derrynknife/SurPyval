"""Public fits on random truncated data, and what the cover says of each.

    python check_fits.py MODEL ROWS COVARIATES UNITS FIRST LAST
"""

import sys
import time
import warnings

import numpy as np

import surpyval as sp
from surpyval.univariate import regression as life_models
from surpyval.univariate.regression import _covering

warnings.simplefilter("ignore")
name, rows = sys.argv[1:3]
p, n, first, last = map(int, sys.argv[3:7])
MODELS = {
    "WeibullPH": sp.WeibullPH,
    "WeibullAFT": sp.WeibullAFT,
    "GumbelPH": sp.GumbelPH,
    "ExponentialPH": sp.ExponentialPH,
    "ExponentialAFT": sp.ExponentialAFT,
    "LogNormalAFT": sp.LogNormalAFT,
    "LogLogisticAFT": sp.AFT(sp.LogLogistic),
    "LogisticPO": sp.LogisticPO,
    "LogLogisticPO": sp.PO(sp.LogLogistic),
    "WeibullPower": sp.AcceleratedLife(sp.Weibull, life_models.Power),
    "WeibullEyring": sp.AcceleratedLife(sp.Weibull, life_models.Eyring),
    "LogNormalPower": sp.AcceleratedLife(sp.LogNormal, life_models.Power),
    "NormalLinear": sp.AcceleratedLife(sp.Normal, life_models.Linear),
    "ExponentialPower": sp.AcceleratedLife(sp.Exponential, life_models.Power),
}


def data(seed):
    """Ages near 10, windows of every kind, some units still running, found
    failed or known to a range."""
    rng = np.random.default_rng([seed, 21])
    Z = np.round(rng.normal(size=(n, p)), 1)
    m = 0.4 * Z.sum(1)
    if "Power" in name or "Eyring" in name or "Linear" in name:
        Z = np.round(np.exp(0.5 * Z), 2) + 0.5
        m = np.log(Z).sum(1)
    x = 10 * np.exp(m + 0.5 * rng.normal(size=n))
    late, ends = rng.random(n) < 0.7, rng.random(n) < 0.6
    if rows == "late":
        ends[:] = False
    tl = np.where(late, x * rng.uniform(0.3, 0.95, n), -np.inf)
    tr = np.where(ends, x * rng.uniform(1.05, 3, n), np.inf)
    c = rng.choice(4, n, p=[0.55, 0.25, 0.1, 0.1])
    c = np.where(c == 2, -1, np.where(c == 3, 2, c))
    if rows != "any":
        c = np.where(c == 1, 1, 0)
    low = np.where(late, tl + 0.5 * (x - tl), 0.6 * x)
    high = np.where(ends, x + 0.5 * (tr - x), 1.4 * x)
    lo = np.where(c == 2, low, np.where(c == -1, high, x))
    hi = np.where(np.isin(c, (2, -1)), high, x)
    pairs = [[a, b] if k == 2 else a for a, b, k in zip(lo, hi, c)]
    return pairs, Z, c, tl, tr


for seed in range(first, last):
    x, Z, c, tl, tr = data(seed)
    t0 = time.perf_counter()
    try:
        model = MODELS[name].fit(x, Z=Z, c=c, tl=tl, tr=tr)
    except Exception as error:
        print(name, seed, type(error).__name__, str(error)[:90], flush=True)
        continue
    t1 = time.perf_counter()
    found = _covering.maximum_of(model)
    t2 = time.perf_counter()
    again = ""
    if found.params is not None:
        ll = -model.model.neg_ll(model.data, *found.params)
        again = f"there {ll + model.neg_ll():.4g}"
    print(
        name,
        rows,
        p,
        seed,
        model.maximum,
        "->",
        found.exists,
        found.verified,
        found.gap,
        f"{found.higher_by:.4g}",
        again,
        found.why,
        f"fit {t1 - t0:.2f}s cover {t2 - t1:.2f}s",
        flush=True,
    )

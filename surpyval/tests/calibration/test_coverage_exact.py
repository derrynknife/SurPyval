"""Coverage of the exact bounds (``method="exact"``, #1639).

An exact interval holds its level at every sample size, by its pivot's
law; Garwood's (the Poisson's, and the HPP's on a time-terminated test)
holds at least its level, being the inversion of a discrete count's
tails. This study checks each at a small sample, where the large-sample
methods fall short, so that a pivot with the wrong degrees of freedom, a
lower and upper end swapped, a sum that leaves out the censored units or
a conditional law integrated wrongly shows as a coverage off its level.

Design (fixed before the first run, 10 December 2026)
-------------------------------------------------------
One study per family and kind of data (``STUDIES``), 1000 replicates
each, the replicates' seeds the children of ``numpy.random.SeedSequence(
[SEED, k])`` with ``k`` the study's position in ``STUDIES``:

- ``Exponential``, rate 0.5: complete, n = 10; type II, 20 units
  stopped at the 8th failure.
- ``Rayleigh``, sigma 2: complete, n = 10.
- ``Weibull`` with its shape fixed at the truth, alpha 10, beta 1.7:
  type II, 15 units stopped at the 6th failure.
- ``Poisson``, mean 2: complete, n = 10 (Garwood).
- ``HPP``, rate 0.3: three items observed to 20 (time terminated,
  Garwood); one item observed to its 8th event (failure terminated).
- ``Uniform`` on (2, 5): complete, n = 8.
- ``Normal``, mu 10, sigma 2, and ``LogNormal``, mu 1, sigma 0.5:
  complete, n = 10.
- ``Weibull``, alpha 10, beta 1.5 (Lawless's conditional intervals):
  complete, n = 10; type II, 20 units stopped at the 10th failure.
- ``Gumbel``, mu 3, sigma 2 (Lawless's): complete, n = 10.

The cells, each a two-sided 95% interval but the last: ``param_cb`` of
every parameter (the fixed shape left out); for the continuous families
``quantile_cb(0.1)`` and ``cb`` on ``sf`` at the true median; and the
one-sided lower 95% bound of ``quantile_cb(0.1)`` (the B10 life), its
upper end infinite. A replicate whose fit or bound raises, or whose bound
is ``nan``, counts as a miss. The rule is the calibration studies' own
(``_montecarlo.check_coverage``): each cell within three Monte Carlo
standard errors and a slack of 0.01 of its level, +/- 0.0307 at 95%.
Garwood's intervals cover at least their level, and at these means
within the tolerance above it.

Results (the first run, 10 December 2026, these seeds)
------------------------------------------------------
13 studies, 52 cells, every one inside its tolerance; no fit or bound
raised. Coverage at 95%, by study (the cells in the order above):

- Exponential, complete 0.958 (each of the three two-sided cells, one
  event, as each is a monotone map of the rate's interval) and 0.954
  (lower); type II 0.945 and 0.951.
- Rayleigh 0.957 and 0.960. Weibull with its shape fixed, type II 0.949
  and 0.959.
- Poisson (Garwood) 0.950. HPP, time terminated (Garwood) 0.966;
  failure terminated 0.946.
- Uniform: a 0.958, b 0.954, the 10% quantile 0.956, sf at the median
  0.960, the lower bound of the 10% quantile 0.955.
- Normal: mu 0.945, sigma 0.947, 0.936, 0.945, 0.944. LogNormal: 0.958,
  0.948, 0.953, 0.958, 0.959.
- Lawless's, Weibull complete: alpha 0.944, beta 0.958, 0.951, 0.946,
  0.956; type II: 0.954, 0.964, 0.963, 0.963, 0.973. Gumbel complete:
  0.957, 0.953, 0.957, 0.960, 0.951.

Lowest, the Normal's 10% quantile, 0.936 (1.0 point and 1.9 standard
errors below); highest, the Weibull type II's lower B10 bound, 0.973 (2.3
points and 3.3 standard errors above, inside the slack). On four cores
the run took 11.4 minutes, the three Lawless studies about seven each.

The independent review's fixes to Lawless's code (each tail of the
conditional law integrated on its own, bounded brackets, ``sf`` and
``Hf`` formed from ``log Hf``) came after this run; the four Weibull and
Gumbel studies were run again with the same seeds and gave every cell
the same coverage to the replicate: the fixes are of tails and edges
these cells do not reach.
"""

import numpy as np
import pytest

import surpyval as sp
from surpyval.recurrent import HPP
from surpyval.tests.calibration._covers import covers
from surpyval.tests.calibration._montecarlo import check_coverage, smoke_reps

#: The code this study checks: a change to it re-runs the study in
#: the release run (.github/calibration_plan.py).
MODULES = (
    "surpyval/univariate/parametric/_exact.py",
    "surpyval/univariate/parametric/_lawless.py",
    "surpyval/univariate/parametric/parametric.py",
    "surpyval/univariate/parametric/distributions/",
    "surpyval/univariate/parametric/discrete_fitter.py",
    "surpyval/recurrent/parametric/",
    "surpyval/recurrent/inference.py",
)
#: The bounds this study covers (_covers.py).
COVERS = (
    covers(
        "test_exact_bounds_cover_at_their_level[Exponential[complete]]",
        "Exponential[complete]",
        ("param_cb", "quantile_cb:qf", "cb:sf"),
        "exact",
    ),
    covers(
        "test_exact_bounds_cover_at_their_level[Rayleigh[complete]]",
        "Rayleigh",
        ("param_cb", "quantile_cb:qf", "cb:sf"),
        "exact",
    ),
    covers(
        "test_exact_bounds_cover_at_their_level[Weibull[complete]]",
        "Weibull[complete]",
        ("param_cb", "quantile_cb:qf", "cb:sf"),
        "exact",
    ),
    covers(
        "test_exact_bounds_cover_at_their_level[Normal[complete]]",
        "Normal",
        ("param_cb", "quantile_cb:qf", "cb:sf"),
        "exact",
    ),
    covers(
        "test_exact_bounds_cover_at_their_level[Uniform[complete]]",
        "Uniform",
        ("param_cb", "quantile_cb:qf", "cb:sf"),
        "exact",
    ),
    covers(
        "test_exact_bounds_cover_at_their_level[LogNormal[complete]]",
        "LogNormal[complete]",
        ("param_cb", "quantile_cb:qf", "cb:sf"),
        "exact",
    ),
    covers(
        "test_exact_bounds_cover_at_their_level[Gumbel[complete]]",
        "Gumbel[complete]",
        ("param_cb", "quantile_cb:qf", "cb:sf"),
        "exact",
    ),
    covers(
        "test_exact_bounds_cover_at_their_level[Poisson[complete]]",
        "Poisson",
        "param_cb",
        "exact",
    ),
    covers(
        "test_exact_bounds_cover_at_their_level[HPP[time terminated]]",
        "HPP",
        "param_cb",
        "exact",
    ),
)

SEED = 20261210
REPS = smoke_reps(1000)
LEVEL = 0.95


def _type_ii(x, r):
    """``x`` stopped at its ``r``-th failure: ``(x, c, n)``."""
    t = np.sort(x)
    return np.r_[t[:r], t[r - 1]], [0] * r + [1], [1] * r + [len(t) - r]


def _hpp_time(rng):
    xs, items, cs = [], [], []
    for item in range(3):
        events = np.cumsum(rng.exponential(1 / 0.3, 40))
        events = events[events < 20.0]
        xs += [*events, 20.0]
        items += [item] * (events.size + 1)
        cs += [0] * events.size + [1]
    return HPP.fit(xs, i=items, c=cs)


#: name: (simulate(rng) -> model, {parameter: truth}, true qf, or None)
STUDIES = {
    "Exponential[complete]": (
        lambda g: sp.Exponential.fit(g.exponential(2.0, 10)),
        {"failure_rate": 0.5},
        lambda p: -np.log1p(-p) / 0.5,
    ),
    "Exponential[type II]": (
        lambda g: sp.Exponential.fit(*_type_ii(g.exponential(2.0, 20), 8)),
        {"failure_rate": 0.5},
        lambda p: -np.log1p(-p) / 0.5,
    ),
    "Rayleigh[complete]": (
        lambda g: sp.Rayleigh.fit(g.rayleigh(2.0, 10)),
        {"sigma": 2.0},
        lambda p: 2.0 * np.sqrt(-2 * np.log1p(-p)),
    ),
    "Weibull[fixed beta, type II]": (
        lambda g: sp.Weibull.fit(
            *_type_ii(10 * g.weibull(1.7, 15), 6), fixed={"beta": 1.7}
        ),
        {"alpha": 10.0},
        lambda p: 10 * (-np.log1p(-p)) ** (1 / 1.7),
    ),
    "Poisson[complete]": (
        lambda g: sp.Poisson.fit(g.poisson(2.0, 10)),
        {"mu": 2.0},
        None,
    ),
    "HPP[time terminated]": (_hpp_time, {"lambda": 0.3}, None),
    "HPP[failure terminated]": (
        lambda g: HPP.fit(np.cumsum(g.exponential(1 / 0.3, 8))),
        {"lambda": 0.3},
        None,
    ),
    "Uniform[complete]": (
        lambda g: sp.Uniform.fit(g.uniform(2.0, 5.0, 8)),
        {"a": 2.0, "b": 5.0},
        lambda p: 2.0 + 3.0 * p,
    ),
    "Normal[complete]": (
        lambda g: sp.Normal.fit(g.normal(10.0, 2.0, 10)),
        {"mu": 10.0, "sigma": 2.0},
        lambda p: 10.0 + 2.0 * _z(p),
    ),
    "LogNormal[complete]": (
        lambda g: sp.LogNormal.fit(g.lognormal(1.0, 0.5, 10)),
        {"mu": 1.0, "sigma": 0.5},
        lambda p: np.exp(1.0 + 0.5 * _z(p)),
    ),
    "Weibull[complete]": (
        lambda g: sp.Weibull.fit(10 * g.weibull(1.5, 10)),
        {"alpha": 10.0, "beta": 1.5},
        lambda p: 10 * (-np.log1p(-p)) ** (1 / 1.5),
    ),
    "Weibull[type II]": (
        lambda g: sp.Weibull.fit(*_type_ii(10 * g.weibull(1.5, 20), 10)),
        {"alpha": 10.0, "beta": 1.5},
        lambda p: 10 * (-np.log1p(-p)) ** (1 / 1.5),
    ),
    "Gumbel[complete]": (
        lambda g: sp.Gumbel.fit(3.0 + 2.0 * np.log(g.exponential(1.0, 10))),
        {"mu": 3.0, "sigma": 2.0},
        lambda p: 3.0 + 2.0 * np.log(-np.log1p(-p)),
    ),
}


def _z(p):
    from scipy.stats import norm

    return norm.ppf(p)


def _cells(model, params, qf):
    """``(label, lower, upper, truth)`` of each cell of one replicate."""
    out = []
    for name, truth in params.items():
        lo, hi = model.param_cb(name, alpha_ci=1 - LEVEL, method="exact")
        out.append((f"param_cb({name})", lo, hi, truth))
    if qf is not None:
        q = model.quantile_cb(0.1, alpha_ci=1 - LEVEL, method="exact")
        out.append(("quantile_cb(0.1)", q[0], q[1], qf(0.1)))
        median = qf(0.5)
        sf = model.cb(median, on="sf", alpha_ci=1 - LEVEL, method="exact")
        out.append(("cb(sf at the median)", sf[0], sf[1], 0.5))
        b10 = model.quantile_cb(
            0.1, alpha_ci=1 - LEVEL, bound="lower", method="exact"
        )
        out.append(("quantile_cb(0.1), lower", b10, np.inf, qf(0.1)))
    return out


@pytest.mark.parametrize("name", list(STUDIES))
def test_exact_bounds_cover_at_their_level(name):
    simulate, params, qf = STUDIES[name]
    k = list(STUDIES).index(name)
    seeds = np.random.SeedSequence([SEED, k]).spawn(REPS)
    labels, lower, upper, truth = None, [], [], None
    n_cells = len(params) + (0 if qf is None else 3)
    for seed in seeds:
        g = np.random.default_rng(seed)
        try:
            cells = _cells(simulate(g), params, qf)
        except Exception:  # (a fit or bound that raises is a miss)
            cells = None
        if cells is None:
            lower.append([np.nan] * n_cells)
            upper.append([np.nan] * n_cells)
            continue
        labels = [c[0] for c in cells]
        truth = np.array([c[3] for c in cells], dtype=float)
        lower.append([float(c[1]) for c in cells])
        upper.append([float(c[2]) for c in cells])
    print(name, labels)
    check_coverage(
        np.array(lower), np.array(upper), truth, LEVEL, f"exact {name}"
    )

"""The coverage of the credible intervals that are not of a parameter, for
the simulation-based calibration of ``test_sbc_region_bayes.py`` and
``test_coverage_degradation_bayes.py``: counted on the fits those studies
make, so that each costs its intervals alone.

In words: the true parameters are drawn from the priors and data simulated
from them, so the interval a fit's own method returns should hold the
quantity's true value in 50% and in 90% of repetitions at those levels. The
true values are written out here from the models' definitions, not taken from
the package.

The quantities and rules were fixed before any was counted (25 Dec 2026).
The seeds are the two studies' own, whose results for the parameters were
known by then.

- ``jelinski_moranda``: the expected failures by 50 and the failure rate at
  50 (``cri``), the faults left, the failure rate now, and the median time to
  the next failure (``quantile_cri``).
- ``littlewood_verrall``: the chance of no failure in the next 5 (``cri``),
  the failure rate now, and the median time to the next failure.
- ``panel``, and ``panel_regression`` for a covariate of 1: the chance of
  being worn at 3, and the expected time worn by 5.
- ``degradation``: the shares of the fleet working and failed at 10, and the
  time by which 10% have failed.

The rules are those of the parameters. Exact engines: within three standard
errors of the level. Laplace (the panel models): 0.90 +- 0.05 and 0.50 +-
0.09. The Jelinski-Moranda faults left are whole numbers, and with none left
the rate now is exactly 0 and the next failure never comes; an interval of
such a quantity holds at least its level, so those three (:data:`ATOMS`) may
not cover less (three standard errors) and may cover more.

Results of the first full run (25 Dec 2026), 300 repetitions each, the
coverage at 50% and at 90%; every rule was met:

- ``jelinski_moranda``: failures by 50 0.483, 0.893; rate at 50 0.490,
  0.890; faults left 0.593, 0.927; rate now 0.480, 0.893; median wait
  0.480, 0.893.
- ``littlewood_verrall``: no failure in 5 0.500, 0.923; rate now 0.497,
  0.927; median wait 0.513, 0.923.
- ``panel``: worn at 3 0.443, 0.887; time worn by 5 0.443, 0.880. (On the
  low side at 50%, as the rates of the same 300 data sets are; see
  ``test_sbc_region_bayes.py``.)
- ``panel_regression``: worn at 3 0.490, 0.910; time worn by 5 0.490,
  0.907.
- ``degradation``: working at 10 0.537, 0.903; failed at 10 the same (one
  is 1 less the other); the time by which 10% have failed 0.500, 0.890.
"""

import numpy as np
from scipy.optimize import brentq
from scipy.stats import norm

from surpyval.tests.calibration._montecarlo import (
    check_rate,
    rate_se,
    smoke_run,
)

LEVELS = (0.5, 0.9)
#: The Jelinski-Moranda quantities with a value of their own that has a
#: chance above 0.
ATOMS = ("faults left", "rate now", "median wait")


class Held:
    """Counts whether each interval of ``quantities(truth, data)`` holds
    its true value, a fit at a time (``kit.sbc``'s ``also``)."""

    def __init__(self, quantities):
        self.quantities = quantities
        self.hits = {}

    def __call__(self, model, truth, data):
        for k, (value, interval) in self.quantities(truth, data).items():
            for level in LEVELS:
                lo, hi = interval(model, 1 - level)
                self.hits.setdefault((k, level), []).append(lo <= value <= hi)

    def check(self, name, exact, atoms=()):
        """Print every coverage, then apply the rules."""
        for (k, level), hits in self.hits.items():
            print(f"{name}, {k}, {level:.0%}: {np.mean(hits):.3f}")
        for (k, level), hits in self.hits.items():
            slack = 0.0
            if not exact and not smoke_run():
                # (the Laplace studies' band, in the terms of check_rate)
                band = {0.5: 0.09, 0.9: 0.05}[level]
                slack = band - 3 * rate_se(level, len(hits))
            check_rate(
                sum(hits),
                len(hits),
                level,
                f"{name}, {k} {level:.0%}",
                slack,
                "lower" if k in atoms else "both",
            )


# Each: the true values, and the fit's interval of each at ``alpha_ci``.
def jelinski_moranda(t, data):
    found = data.size - 1
    N, phi = int(np.round(t["N"])), t["phi"]
    left = N - found
    return {
        "failures by 50": (
            -N * np.expm1(-phi * 50),
            lambda m, a: m.model.cri(50.0, on="cif", alpha_ci=a),
        ),
        "rate at 50": (
            N * phi * np.exp(-phi * 50),
            lambda m, a: m.model.cri(50.0, on="iif", alpha_ci=a),
        ),
        "faults left": (
            left,
            lambda m, a: m.model.remaining_faults_cri(alpha_ci=a),
        ),
        "rate now": (
            phi * left,
            lambda m, a: m.model.current_rate_cri(alpha_ci=a),
        ),
        "median wait": (
            np.log(2) / (phi * left) if left else np.inf,
            lambda m, a: m.model.quantile_cri(0.5, alpha_ci=a),
        ),
    }


def littlewood_verrall(t, data):
    alpha, psi = t["alpha"], t["beta0"] + t["beta1"] * (data.size + 1)
    return {
        "no failure in 5": (
            (psi / (psi + 5.0)) ** alpha,
            lambda m, a: m.cri(5.0, alpha_ci=a),
        ),
        "rate now": (alpha / psi, lambda m, a: m.current_rate_cri(alpha_ci=a)),
        "median wait": (
            psi * (2.0 ** (1 / alpha) - 1),
            lambda m, a: m.quantile_cri(0.5, alpha_ci=a),
        ),
    }


def _worn(q, r):
    """The chance of being worn at 3 and the expected time worn by 5, the
    rates of wearing ``q`` and of failing ``r``."""
    share = q / (r - q)
    return (
        share * (np.exp(-3 * q) - np.exp(-3 * r)),
        share * (-np.expm1(-5 * q) / q + np.expm1(-5 * r) / r),
    )


def panel(t, data):
    q, r = t.values()
    chance, stay = _worn(q, r)
    return {
        "worn at 3": (
            chance,
            lambda m, a: m.occupancy_cri(3.0, "worn", alpha_ci=a),
        ),
        "time worn by 5": (
            stay,
            lambda m, a: m.length_of_stay_cri(5.0, "worn", alpha_ci=a),
        ),
    }


def panel_regression(t, data):
    q, r, b, d = t.values()
    chance, stay = _worn(q * np.exp(b), r * np.exp(d))
    return {
        "worn at 3": (
            chance,
            lambda m, a: m.occupancy_cri(3.0, [1.0], "worn", alpha_ci=a),
        ),
        "time worn by 5": (
            stay,
            lambda m, a: m.length_of_stay_cri(5.0, [1.0], "worn", alpha_ci=a),
        ),
    }


def degradation(t, data):
    """A unit has failed by ``x`` once its line is at 12 or above (one
    that starts there, a chance below 1e-5 at every likely truth, apart)."""

    def failed(x):
        var = (
            t["sd_a"] ** 2
            + (x * t["sd_b"]) ** 2
            + 2 * x * t["corr_a_b"] * t["sd_a"] * t["sd_b"]
        )
        return norm.cdf((t["a"] + t["b"] * x - 12.0) / np.sqrt(var))

    if norm.cdf(t["b"] / t["sd_b"]) <= 0.1:
        b10 = np.inf
    else:
        far = 20.0
        while failed(far) < 0.1:
            far *= 2.0
        b10 = brentq(lambda x: failed(x) - 0.1, 1e-9, far, rtol=1e-12)
    return {
        "working at 10": (
            1 - failed(10.0),
            lambda m, a: m.cri(10.0, on="sf", alpha_ci=a),
        ),
        "failed at 10": (
            failed(10.0),
            lambda m, a: m.cri(10.0, on="ff", alpha_ci=a),
        ),
        "B10": (b10, lambda m, a: m.quantile_cri(0.1, alpha_ci=a)),
    }

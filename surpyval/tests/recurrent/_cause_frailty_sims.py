"""Items with two types of event and a gamma frailty on both, simulated
from the definition, not with the package: each item's frailty, a Poisson
count of each type given it, and the times given the count. Used by
``test_cause_specific_frailty.py`` and the calibration study.

``leak`` has the power-law intensity ``(t / 40) ** 1.3`` and a log rate
ratio of 0.6 for the binary covariate; ``seize`` ``(t / 50) ** 0.9`` and
-0.4. The items are watched from 0 to a uniform (30, 90) age."""

import numpy as np

TYPES = ("leak", "seize")
ALPHA = {"leak": 40.0, "seize": 50.0}
BETA = {"leak": 1.3, "seize": 0.9}
COEF = {"leak": 0.6, "seize": -0.4}
#: In the order of ``parameter_names``, before theta
TRUTH = np.array(
    [v for k in TYPES for v in (ALPHA[k], BETA[k], COEF[k])], dtype=float
)


def cif(t, z, kind):
    """The mean number of events of type ``kind`` by ``t``."""
    return (np.asarray(t, dtype=float) / ALPHA[kind]) ** BETA[kind] * np.exp(
        COEF[kind] * z
    )


def draw(rng, items, theta):
    """The rows ``x, i, c, e, Z`` of ``items`` items, as ``fit`` takes
    them, and each item's frailty."""
    u = np.ones(items) if theta == 0 else rng.gamma(1 / theta, theta, items)
    end = rng.uniform(30.0, 90.0, items)
    x, i, c, e, Z = [], [], [], [], []
    for unit in range(items):
        z = unit % 2
        events = []
        for kind in TYPES:
            top = cif(end[unit], z, kind)
            n = rng.poisson(u[unit] * top)
            at = np.exp(COEF[kind] * z)
            times = ALPHA[kind] * (rng.uniform(0.0, top, n) / at) ** (
                1 / BETA[kind]
            )
            events += [(t, kind) for t in times]
        events.sort()
        x += [t for t, _ in events] + [end[unit]]
        e += [k for _, k in events] + [None]
        c += [0] * len(events) + [1]
        i += [unit] * (len(events) + 1)
        Z += [[float(z)]] * (len(events) + 1)
    data = {"x": np.array(x), "i": np.array(i), "c": np.array(c), "e": e}
    data["Z"] = np.array(Z)
    return data, u

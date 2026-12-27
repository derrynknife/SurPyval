"""Histories for which Ghosh and Lin's proportional means model holds.

Unit ``i`` has a frailty ``u``, gamma with mean 1 and variance ``theta``,
a terminal event with hazard ``u h(Z)``, ``h(Z) = H0 exp(gamma'Z)``, and
recurrent events, while it lives, from a Poisson process with rate

    u R0 exp(beta'Z) (1 + theta h(Z) t)^(1 + 1/theta).

Why the mean is then proportional. The mean rate of events at ``t``, over
all the units with covariates ``Z``, dead or alive, is
``E[u 1(D > t)]`` times the rest of the rate. Given ``u`` a unit is alive
at ``t`` with the chance ``exp(-u h t)``, and for the gamma frailty
``E[u exp(-u s)]``, minus the derivative of its Laplace transform ``(1 +
theta s)^(-1/theta)``, is ``(1 + theta s)^(-1/theta - 1)``. At ``s = h t``
that cancels the last factor of the rate, so the mean rate is ``R0
exp(beta'Z)`` and

    mu(t | Z) = R0 t exp(beta'Z)

exactly, though the terminal event depends on the covariates and, through
the frailty, on the events. Observation ends at a uniform time, whatever
the covariates and the events."""

import numpy as np

BETA = np.array([0.5, -0.4])
GAMMA = np.array([0.7, 0.3])
R0, H0, THETA = 0.5, 0.15, 0.5
FOLLOW_UP = (1.0, 6.0)


def draw(rng, Z, beta=BETA, h=None):
    """The arrays ``GhoshLin.fit`` takes, for units of covariates ``Z``
    (``h`` in place of the hazards ``h(Z)``, one per unit)."""
    Z = np.asarray(Z, dtype=float)
    units = Z.shape[0]
    if h is None:
        h = H0 * np.exp(Z @ GAMMA)
    u = rng.gamma(1 / THETA, THETA, units)
    death = rng.exponential(size=units) / (u * h)
    stop = rng.uniform(*FOLLOW_UP, units)
    end = np.minimum(death, stop)
    # The cumulative rate is scale ((1 + theta h t)^power - 1)
    power = 2 + 1 / THETA
    scale = u * R0 * np.exp(Z @ np.asarray(beta)) / (THETA * h * power)
    total = scale * ((1 + THETA * h * end) ** power - 1)
    counts = rng.poisson(total)
    unit = np.repeat(np.arange(units), counts)
    mass = rng.uniform(size=unit.size) * total[unit]
    x = ((1 + mass / scale[unit]) ** (1 / power) - 1) / (THETA * h[unit])
    i = np.r_[unit, np.arange(units)]
    return {
        "x": np.r_[x, end],
        "Z": Z[i],
        "i": i,
        "c": np.r_[np.zeros(unit.size, int), np.ones(units, int)],
        "terminal": np.r_[np.zeros(unit.size, int), death <= stop].astype(int),
    }


def covariates(rng, units):
    return np.column_stack(
        [rng.integers(0, 2, units).astype(float), rng.uniform(-1, 1, units)]
    )

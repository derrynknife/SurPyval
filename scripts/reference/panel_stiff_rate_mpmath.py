"""An independent reference for the panel likelihood at a stiff rate.

The question (raised in review of the parametric panel bootstrap): on
one bootstrap resample of an illness-death panel, the negative
log-likelihood at 100 times the fitted ill -> dead rate came out *below*
the fit's, which the fit reported as a verified maximum. Either the
matrix exponential is inaccurate at stiff rates, or the fit is not at
the maximum.

This computes the likelihood without any SurPyval code: the constant
hazards make the model a time-homogeneous Markov chain, whose transition
matrix over a gap ``dt`` is ``expm(Q dt)`` (Kalbfleisch and Lawless
1985). A state seen at a visit contributes ``P(dt)[a, b]``; a death timed
exactly from an unknown state contributes ``sum_k P(dt)[a, k] q[k,
dead]`` (msm's obstype 3). Every state is seen at every visit here, so
each gap is a factor of its own. The exponentials are taken with
``mpmath.expm`` at 50 significant digits, and again with
``scipy.linalg.expm`` for comparison.

The data are those of ``_illness_death(25, 13, q=(0.04, 0.08, 0.5))`` in
``surpyval/tests/multistate/test_parametric_panel_bootstrap.py``,
resampled as the bootstrap draws subjects (``numpy.random.default_rng(2)``,
25 of 25 with replacement, the third of 40 draws), rebuilt here with
numpy alone. The rates are the fit's, printed by SurPyval.

Result (50 digits; the scipy values agree to 1e-13):

=====  ==================
ill -> dead   neg_ll
=====  ==================
x1     37.4919588180211
x2     37.4991905460458
x10    37.5075677214081
x100   37.5094529593666
x1000  37.5096414668737
=====  ==================

The likelihood falls along that rate: the fit is the maximum in that
direction, and ``expm`` is accurate. The lower value seen in review
(33.32 at x100) is the forward-clock likelihood evaluated on the grid
planned at the fit (12 nodes), where ill -> dead's increment over a step
passed ``_forward._CERTAIN``, then 700, and was clipped; on the grid
planned at that point (77 nodes) it was 37.5095, as here. With the cap
at 1e30 (#1741) it is these values on either grid
(``surpyval/tests/multistate/test_forward_cap.py``). What the fit's label
missed is healthy -> dead (9.7e-9) running to 0: with it at 0 the
negative log-likelihood is lower than the fit's, by 1.4e-9.

Run with ``python scripts/reference/panel_stiff_rate_mpmath.py``.
"""

import mpmath as mp
import numpy as np
from scipy.linalg import expm

mp.mp.dps = 50
STATES = {"healthy": 0, "ill": 1, "dead": 2}
#: The fit's rates on the resample: healthy -> ill, healthy -> dead,
#: ill -> dead.
RATES = (0.11954531267658879, 9.705321531425614e-09, 68.49073497855872)


def illness_death(n, seed, q, visits=5):
    """The test's fixture: constant hazards, every unit healthy at 0 and
    visited at 0, 1, ... (deaths timed exactly)."""
    rng = np.random.default_rng(seed)
    units = []
    for _ in range(n):
        z = float(rng.integers(0, 2))
        scale = np.exp(0.4 * z)
        t1 = rng.exponential(1 / (q[0] * scale))
        t2 = rng.exponential(1 / (q[1] * scale))
        t3 = t1 + rng.exponential(1 / (q[2] * scale))
        death = min(t2, t3) if t1 < t2 else t2
        rows = []
        for k in range(visits + 1):
            if k >= death:
                rows.append((death, "dead"))
                break
            rows.append(
                (float(k), "ill" if t1 <= k and t1 < t2 else "healthy")
            )
        units.append(rows)
    return units


def resample(units, seed=2, n_boot=40, which=2):
    rng = np.random.default_rng(seed)
    draws = [
        rng.integers(0, len(units), size=len(units)) for _ in range(n_boot)
    ]
    return [units[u] for u in draws[which]]


def generator(rates, number):
    a, b, c = (number(r) for r in rates)
    zero = number(0)
    return [[-(a + b), a, b], [zero, -c, c], [zero, zero, zero]]


def neg_ll(units, rates, precise):
    Q = generator(rates, mp.mpf if precise else float)
    total = mp.mpf(0) if precise else 0.0
    for rows in units:
        for (t0, s0), (t1, s1) in zip(rows[:-1], rows[1:]):
            a, b = STATES[s0], STATES[s1]
            if precise:
                P = mp.expm(mp.matrix(Q) * mp.mpf(t1 - t0))
            else:
                P = expm(np.array(Q) * (t1 - t0))
            if s1 == "dead":
                value = sum(P[a, k] * Q[k][b] for k in range(3) if k != b)
            else:
                value = P[a, b]
            total += mp.log(value) if precise else np.log(value)
    return -total


def main():
    units = resample(illness_death(25, 13, (0.04, 0.08, 0.5)))
    for factor in (1, 2, 10, 100, 1000):
        rates = (RATES[0], RATES[1], RATES[2] * factor)
        print(
            f"ill -> dead x{factor}: mpmath "
            f"{mp.nstr(neg_ll(units, rates, True), 15)}, scipy "
            f"{float(neg_ll(units, rates, False))!r}"
        )
    at_zero = (RATES[0], 0.0, RATES[2])
    print(
        "healthy -> dead at 0: mpmath "
        f"{mp.nstr(neg_ll(units, at_zero, True), 15)}"
    )


if __name__ == "__main__":
    main()

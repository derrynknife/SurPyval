"""Simulated panel data whose visits can record the wrong state: the
data of the hidden Markov (misclassification) tests, studies and
reference fixtures.

A unit's true state follows a time-homogeneous Markov chain with
intensity matrix ``Q`` from a first state drawn from ``pi``; it is
visited at its start and then every ``uniform(*gap)`` time units until
a ``uniform(*follow)`` end of follow-up, and each visit records state
``o`` with probability ``E[true, o]``. An entry into the state
``exact`` (an absorbing one, never misread) is recorded at its exact
time, and ends the unit's rows.
"""

import numpy as np


def simulate(
    rng,
    n,
    Q,
    E,
    pi,
    states,
    gap=(0.5, 1.5),
    follow=(4.0, 8.0),
    exact=None,
    multiplier=None,
):
    """``(x, s, i, true)``: the visit times, the recorded states, the
    units and the true states, one row per visit.

    ``multiplier`` (one per unit) multiplies every intensity of the
    unit, for a covariate that acts on all of them alike.
    """
    Q = np.asarray(Q, dtype=float)
    E = np.asarray(E, dtype=float)
    K = Q.shape[0]
    dead = None if exact is None else list(states).index(exact)
    x, s, i, true = [], [], [], []
    for unit in range(n):
        m = 1.0 if multiplier is None else float(multiplier[unit])
        end = rng.uniform(*follow)
        state = int(rng.choice(K, p=pi))
        t, path = 0.0, [(0.0, state)]
        while Q[state, state] < 0:
            t += rng.exponential(1.0 / (-Q[state, state] * m))
            if t >= end:
                break
            p = np.clip(Q[state], 0.0, None)
            state = int(rng.choice(K, p=p / p.sum()))
            path.append((t, state))
        death = path[-1][0] if dead is not None and state == dead else None
        visits = [0.0]
        while True:
            nxt = visits[-1] + rng.uniform(*gap)
            if nxt >= end:
                break
            visits.append(nxt)
        visits.append(end)
        for v in visits:
            if death is not None and v >= death:
                x.append(death), s.append(states[dead])
                i.append(unit), true.append(states[dead])
                break
            now = [st for u, st in path if u <= v][-1]
            seen = int(rng.choice(K, p=E[now]))
            x.append(v), s.append(states[seen])
            i.append(unit), true.append(states[now])
    return (
        np.array(x),
        np.array(s, dtype=object),
        np.array(i),
        np.array(true, dtype=object),
    )

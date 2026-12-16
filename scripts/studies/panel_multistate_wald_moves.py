"""Coverage of the Wald bounds of a panel multi-state fit against the
number of observed moves of each transition: the evidence for the
threshold of ``ParametricPanelMultiState``'s warning on few moves
(SurPyval #1599).

The model: a progressive illness-death model on each clock
(``ParametricPanelMultiState(clock="reset")``, the likelihood of
``_panel_likelihood.ResetPanelLikelihood``, and ``clock="forward"``,
``ForwardPanelLikelihood``: the warning is on both), Weibull hazards of
the time in the state, or since the start on the forward clock (healthy ->
ill scale 8 shape 1.3, healthy -> dead scale 30 shape 1, ill -> dead
scale 10 shape 1.2: those of ``test_coverage_multistate_panel_cycles.py``
without the way back, so that a fit takes seconds). Units start healthy
at 0 and are seen every 1 until a uniform (5, 10) end
(``surpyval.tests.multistate._inspected.visits``), deaths timed exactly.
``N`` = 15, 30, 60, 120 and 240 units, 100 replicates each on each
clock; replicate ``r`` of size ``N`` uses the seed ``[20261209, N, r]``
on the reset clock and ``[20261210, N, r]`` on the forward clock.

The observed moves of a transition ``a -> b`` are the pairs of
consecutive visits of a unit seen in ``a`` and then in ``b`` (R
``msm``'s ``statetable.msm``), as the warning counts them.

The rule, fixed before any run: every (replicate, transition) gives its
observed moves ``c`` and whether the 95% Wald bound on the log of each
of its two parameters (``exp(log p +- 1.96 se / p)``) holds the truth (a
fit that fails, or a standard error that is not finite, does not). They
are pooled over sizes and transitions in the bins of ``c`` [0, 5),
[5, 10), [10, 15), [15, 20), [20, 30), [30, 50) and [50, inf). The
threshold is the lower edge of the lowest bin from which that bin and
every bin above it cover at least 0.90 for the scale and for the shape:
twice the nominal 5% of misses at most. The rule is applied to each
clock; the warning's threshold is the larger of the two, and below it
the warning is given.
The share of runaway fits (a scale over 100 times its truth) and the
ratio of the mean reported standard error to the spread of the log
estimates for each (``N``, transition) are reported alongside, not used
by the rule.

    python scripts/studies/panel_multistate_wald_moves.py [workers]

About 1.5 hours on two cores.

Results (run 10 Dec 2026). The 95% log-scale Wald coverage, scale and
shape, by bin of observed moves (count of transition-replicates):

=========  =============  =============  =============  =============
bin        reset: n       reset: cover   forward: n     forward: cover
=========  =============  =============  =============  =============
[0, 5)     314            0.736, 0.748   291            0.784, 0.777
[5, 10)    280            0.807, 0.836   288            0.868, 0.858
[10, 15)   182            0.896, 0.901   184            0.880, 0.913
[15, 20)   145            0.924, 0.924   131            0.947, 0.954
[20, 30)   149            0.933, 0.953   163            0.933, 0.957
[30, 50)   229            0.939, 0.921   226            0.956, 0.947
[50, inf)  201            0.940, 0.930   217            0.940, 0.945
=========  =============  =============  =============  =============

Runaway fits: 8.3% (reset) and 5.8% (forward) below 5 moves, at most
1.6% in [5, 15), none from 15 up but one bin of 0.7%. By the rule the
threshold is 15 on each clock (the bin [10, 15) covers 0.896 and 0.880
for the scale), so ``FEW_MOVES = 15``. The standard error over the
spread of the log estimates is in the hundreds for transitions of 2 to
5 moves on average (healthy -> dead at 15 and 30 units) and 0.54 to 1.27
from about 10 up.
"""

import sys
import warnings
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from surpyval.multistate import ParametricPanelMultiState, TransitionMatrix
from surpyval.tests.multistate._inspected import NAMES, visits

PARS = {
    ("healthy", "ill"): (8.0, 1.3),
    ("healthy", "dead"): (30.0, 1.0),
    ("ill", "dead"): (10.0, 1.2),
}
TM = TransitionMatrix(list(PARS))
TRUTH = np.concatenate([PARS[p] for p in TM.transitions])
SIZES = (15, 30, 60, 120, 240)
REPS = 100
EDGES = (0, 5, 10, 15, 20, 30, 50, np.inf)
CODE = {"healthy": 1, "ill": 2, "dead": 3}
Z = 1.959963984540054


def moves(ids, states):
    ids, states = np.asarray(ids), np.asarray(states)
    same = ids[1:] == ids[:-1]
    a, b = states[:-1][same], states[1:][same]
    return np.array(
        [np.sum((a == CODE[f]) & (b == CODE[t])) for f, t in TM.transitions]
    )


def one(job):
    clock, n, r = job
    seed = [20261209 if clock == "reset" else 20261210, n, r]
    ids, times, states, _ = visits(n, seed, PARS, clock=clock)
    c = moves(ids, states)
    s = np.array([NAMES[int(v)] for v in states], dtype=object)
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = ParametricPanelMultiState.fit(
                times,
                s,
                ids,
                obstype=np.where(s == "dead", "exact_entry", "panel"),
                transitions=TM,
                clock=clock,
            )
        est, se = np.asarray(m.params), np.asarray(m.standard_errors())
    except Exception:  # noqa: BLE001 (a failed fit does not cover)
        est = se = np.full(TRUTH.size, np.nan)
    return n, r, c, est, se


def main(workers=2):
    for clock in ("reset", "forward"):
        jobs = [(clock, n, r) for n in SIZES for r in range(REPS)]
        with ProcessPoolExecutor(workers) as pool:
            out = list(pool.map(one, jobs, chunksize=1))
        print(f"\nclock={clock!r}")
        report(out)


def report(out):
    rows = []  # (n, transition, c, est(2), se(2))
    for n, r, c, est, se in out:
        for k in range(len(TM.transitions)):
            rows.append(
                (n, k, c[k], est.reshape(-1, 2)[k], se.reshape(-1, 2)[k])
            )
    print("bin            count  cover(scale) cover(shape) runaway")
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        sel = [x for x in rows if lo <= x[2] < hi]
        if not sel:
            continue
        cov = np.zeros(2)
        run = 0
        for n, k, c, est, se in sel:
            t = TRUTH.reshape(-1, 2)[k]
            w = Z * se / est
            ok = (est * np.exp(-w) <= t) & (t <= est * np.exp(w))
            cov += np.where(np.isfinite(w), ok, False)
            run += bool(~np.isfinite(est[0]) or est[0] > 100 * t[0])
        m = len(sel)
        print(
            f"[{lo:>2}, {hi:>4})  {m:6d}  {cov[0] / m:12.3f} "
            f"{cov[1] / m:12.3f} {run / m:7.3f}"
        )
    print("\nN  transition  mean moves  se/sd(log scale)  se/sd(log shape)")
    for n in SIZES:
        for k, p in enumerate(TM.transitions):
            sel = [x for x in rows if x[0] == n and x[1] == k]
            c = np.mean([x[2] for x in sel])
            est = np.array([x[3] for x in sel])
            se = np.array([x[4] for x in sel])
            ok = np.all(np.isfinite(est) & np.isfinite(se) & (est > 0), 1)
            lse = se[ok] / est[ok]
            ratio = lse.mean(0) / np.log(est[ok]).std(0, ddof=1)
            print(
                f"{n:3d}  {p[0]}->{p[1]:8s} {c:6.1f} "
                f"{ratio[0]:14.3f} {ratio[1]:16.3f}"
            )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 2)

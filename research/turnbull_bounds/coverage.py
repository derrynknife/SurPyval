"""Coverage of Turnbull's default bounds with inspections and withdrawals.

    python research/turnbull_bounds/coverage.py [samples]

60 lives, Weibull (10, 2), each inspected at every multiple of a step. A
share of the units has a withdrawal age, uniform in (0, 4): one still
working at its last inspection by then is running at that inspection. The
95% bounds of the survival are taken with the variance as it is now (the
observed counts, #2452) and as it was (Greenwood's sum over the expected
counts of the estimate), on the same fits. Seeds were fixed before the first
run: ``[2452, step, 100 * share, sample]``.
"""

import sys

import numpy as np

import surpyval as sp
from surpyval.utils.warnings import ignoring_warnings

LIVES, HORIZON = 60, 4.0
#: The ages at which the survival is asked for, inspections of each step
AGES = {1: (4.0, 8.0), 3: (3.0, 9.0)}
ESTIMATORS = ("Fleming-Harrington", "Kaplan-Meier")


def sample(step, share, seed):
    rng = np.random.default_rng([2452, step, round(100 * share), seed])
    life = 10.0 * rng.weibull(2.0, LIVES)
    leaves = np.where(
        rng.random(LIVES) < share, rng.uniform(0, HORIZON, LIVES), np.inf
    )
    x = np.floor(life / step)[:, None] * step + np.array([0.0, step])
    c = np.full(LIVES, 2)
    gone = leaves < x[:, 1]
    x[gone] = (np.floor(leaves[gone] / step) * step)[:, None]
    c[gone] = 1
    return x, c


def main(samples):
    # (the last column is the ratio of the mean widths)
    print("step share estimator           age   before  now     width")
    for step, ages in AGES.items():
        truth = np.exp(-((np.array(ages) / 10.0) ** 2))
        for share in (0.0, 0.3, 0.6):
            for estimator in ESTIMATORS:
                held = np.zeros((2, 2))
                width = np.zeros((2, 2))
                for seed in range(samples):
                    x, c = sample(step, share, seed)
                    with ignoring_warnings():
                        model = sp.Turnbull.fit(
                            x, c=c, turnbull_estimator=estimator
                        )
                        now = model.cb(ages)
                        model.greenwood = sp.Turnbull._compute_var(
                            estimator, model.r, model.d
                        )
                        was = model.cb(ages)
                    for k, cb in enumerate((was, now)):
                        held[k] += (cb[:, 0] <= truth) & (truth <= cb[:, 1])
                        width[k] += np.ptp(cb, axis=1)
                for j, age in enumerate(ages):
                    print(
                        f"{step:4d} {share:5.1f} {estimator:19s} {age:4.0f}"
                        f"   {held[0, j] / samples:.3f}  "
                        f"{held[1, j] / samples:.3f}   "
                        f"{width[1, j] / width[0, j]:.2f}",
                        flush=True,
                    )


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 1000)

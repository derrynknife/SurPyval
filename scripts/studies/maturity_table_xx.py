"""MIL-HDBK-00189A section 7.8.3, TABLE XX, run again: the discrete
maturity projection's simulation.

The handbook's design: ``k = 50`` modes, chances beta with mean 2e-3 and
variance 2e-4 (pseudo trials ``n = mu (1 - mu) / var - 1``), 350 trials,
fix-effectiveness factors beta with mean 0.8 (taken as Beta(4, 1)), 300
tests (3,000 here, for a steadier average). Each column is the average
over tests of:

- ``true``: the realised reliability once the seen modes are fixed
  (eq. 7.8-6);
- ``stein``: the Stein projection with the chances known (eq. 7.8-7);
- ``mme_k``, ``mme_inf``, ``mle_k``, ``mle_inf``: eqs. 7.8-15, 7.8-16,
  7.8-22 and 7.8-25, ``adpm_stein_projection`` with ``k=50`` or the
  many-modes form.

Tests with no repeated mode, which the projections refuse, are left out.

The printed many-modes columns (0.9786 and 0.9784) are not those of eqs.
7.8-16 and 7.8-25; ``*_unseen_kT`` gives the many-modes form with the
modes not seen counted as ``exp[-(1 - theta) N / (k T)]`` (the finite
form's per-mode share, ``k = 50``) in place of ``exp[-(1 - theta) N /
T]``, which reproduces them::

    python scripts/studies/maturity_table_xx.py [seed] [tests]
"""

import sys
import warnings
from collections import defaultdict

import numpy as np

from surpyval.recurrent import adpm_stein_projection
from surpyval.tests.recurrent._maturity_sims import discrete_stein

K, T, MU, VAR = 50, 350, 2e-3, 2e-4
PRINTED = {
    "true": 0.9763,
    "stein": 0.9740,
    "mme_k": 0.9738,
    "mme_inf": 0.9786,
    "mle_k": 0.9756,
    "mle_inf": 0.9784,
}


def main(seed: int = 1, tests: int = 3000) -> None:
    warnings.simplefilter("ignore")
    n = MU * (1 - MU) / VAR - 1
    x = n * MU
    rng = np.random.default_rng(seed)
    cols = defaultdict(list)
    refused = 0
    for _ in range(tests):
        p = rng.beta(x, n - x, K)
        f = rng.binomial(T, p)
        d = rng.beta(4, 1, K)
        seen = f > 0
        failures = {int(j): int(f[j]) for j in np.flatnonzero(seen)}
        fef = {int(j): float(d[j]) for j in np.flatnonzero(seen)}
        try:
            row = {}
            for est, name in (("moments", "mme"), ("mle", "mle")):
                fin = adpm_stein_projection(
                    failures, T, fef, k=K, estimator=est
                )
                inf = adpm_stein_projection(failures, T, fef, estimator=est)
                row[f"{name}_k"] = fin.projected_reliability
                row[f"{name}_inf"] = inf.projected_reliability
                seen_part = inf.projected_reliability / inf.unseen_reliability
                row[f"{name}_inf_unseen_kT"] = seen_part * np.exp(
                    -(1 - inf.theta) * f.sum() / (K * T)
                )
        except ValueError:
            refused += 1
            continue
        cols["true"].append(
            np.prod(1 - (1 - d[seen]) * p[seen]) * np.prod(1 - p[~seen])
        )
        cols["stein"].append(discrete_stein(p, f, d, T))
        for key, value in row.items():
            cols[key].append(value)
    print(f"seed {seed}: {tests - refused} tests kept, {refused} refused")
    for key, values in cols.items():
        printed = PRINTED.get(key)
        tail = "" if printed is None else f"   (printed {printed:.4f})"
        print(f"  {key:18s} {np.mean(values):.4f}{tail}")


if __name__ == "__main__":
    main(*(int(a) for a in sys.argv[1:]))

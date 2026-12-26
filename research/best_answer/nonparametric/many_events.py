"""From how many events on is a panel regression "not proven"?

Ten seeds each: ``units`` units, 1 to 5 inspections each, ``p`` covariates, and
a mean scaled for about ``events`` events in all. Printed: how many of the ten
fits are verified, and the largest finite gap.

    python many_events.py UNITS P HOW
"""

import sys
import warnings

import numpy as np

from surpyval.recurrent import PanelCountRegression

warnings.simplefilter("ignore")
units, p, how = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
for power in range(3, 7):
    verified, gaps, others = 0, [], []
    for seed in range(10):
        rng = np.random.default_rng([units, p, power, seed])
        slopes = np.linspace(-0.5, 0.8, p)
        rows = []
        for unit in range(units):
            t = np.sort(rng.uniform(1, 20, rng.integers(1, 6)))
            z = rng.normal(size=p)
            rows.append((unit, t, z, np.exp(z @ slopes)))
        ends = [r * t[-1] ** 1.3 for _, t, _, r in rows]
        scale = 10.0**power / sum(ends)
        x, n, i, Z = [], [], [], []
        for unit, t, z, r in rows:
            means = np.diff(np.r_[0, t**1.3]) * r * scale
            x += list(t)
            n += list(rng.poisson(means))
            i += [unit] * len(t)
            Z += [z] * len(t)
        try:
            fit = PanelCountRegression.fit(x, np.array(Z), n, i=i, how=how)
        except ValueError as error:
            others.append(str(error)[:50])
            continue
        verified += fit.maximum == "verified"
        if fit.maximum != "verified":
            others.append(f"{fit.maximum} (converged {fit.converged})")
        if fit.maximum_gap is not None and np.isfinite(fit.maximum_gap):
            gaps.append(fit.maximum_gap)
    print(
        f"{units} units, p={p}, {how}, 1e{power} events: {verified}/10",
        f"largest gap {max(gaps, default=np.nan):.1e}",
        sorted(set(others)),
        flush=True,
    )

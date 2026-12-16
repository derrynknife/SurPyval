# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
"""Trace _PsiBoundSearch on GoelOkumoto's iif(50) upper bound, two-sided.

Run from a worktree's root:  python goel_trace.py ALPHA [ALPHA ...]
For each level: a fresh fit, iif_cb([10, 50]) two-sided, and for the
t = 50 search's upper side which branch of _solve_side answered, what
settle and inside_extreme did, the deviance at the answer's point, the
points known and the walks' tips.
"""

import sys
import warnings

sys.path.insert(0, ".")
warnings.simplefilter("ignore")

import numpy as np

import surpyval
from surpyval._likelihood_ratio import search as S
from surpyval.tests.conformance import registry as reg

print(surpyval.__file__.split("/worktrees/")[1].split("/")[0])
LOG = []


def wrap(name):
    orig = getattr(S._PsiBoundSearch, name)

    def f(self, *a, **k):
        out = orig(self, *a, **k)
        LOG.append((id(self), name, a[:1], out, self))
        return out

    setattr(S._PsiBoundSearch, name, f)


for n in (
    "_solve_side",
    "from_trace",
    "ladder",
    "probe_edges",
    "_best_direct",
    "_retry_beyond",
    "walk_profile",
    "inside_extreme",
    "settle",
    "solve_side",
):
    wrap(n)

case = reg.CASE_BY_NAME["GoelOkumoto"]
for alpha in [float(a) for a in sys.argv[1:]]:
    LOG.clear()
    m = case.fit(case.data())
    got = np.asarray(
        m.iif_cb(np.array([10.0, 50.0]), alpha_ci=alpha, method="lr")
    )
    print(f"\n=== alpha {alpha:g}: iif(50) bounds {got[1]}")
    # the t = 50 search is the second instance created
    ids = list(dict.fromkeys(i for i, *_ in LOG))
    sid = ids[-1]
    up = False
    for i, name, args, out, self in LOG:
        if i != sid:
            continue
        if name == "solve_side" and args and args[0] == 1.0:
            up = True
        d = args[0] if args else None
        if d is not None and not isinstance(d, float):
            d = None
        val = out
        if isinstance(out, tuple):
            val = out[0]
        if isinstance(val, float) or val is None:
            v = (
                None
                if val is None
                else float(np.exp(val)) if np.isfinite(val) else val
            )
        else:
            v = val
        print(f"  {name:15s} dir={d} -> log={val!r} iif={v}")
    self = LOG[-1][4]
    print("  crit", self.crit, "psi_hat iif", float(np.exp(self.psi_hat)))
    print(
        "  known (iif, dev):",
        sorted(
            (round(float(np.exp(p)), 6), round(float(self.dev_u(u)), 4))
            for p, u in self.known
        )[-6:],
    )
    tips = [max(w, key=lambda k: k[0]) for w in self.walks]
    print(
        "  walk tips (iif, dev, theta):",
        [
            (
                round(float(np.exp(p)), 6),
                round(float(self.dev_u(u)), 4),
                np.round(self.theta_of(u), 6).tolist(),
            )
            for p, u in tips
        ],
    )
    if self.settled_at is not None:
        u = self.settled_at
        print(
            "  settled_at: iif",
            float(np.exp(self.psi_u(u))),
            "dev",
            float(self.dev_u(u)),
            "theta",
            self.theta_of(u),
        )
    print("  unsettled sides", self.unsettled_sides)

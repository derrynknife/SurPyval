# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/refactor")
import lr_reference as R
import numpy as np

import surpyval

print(surpyval.__file__)
from surpyval._likelihood_ratio.search import critical_value
from surpyval.tests.conformance import registry as reg

c = reg.CASE_BY_NAME["ConformanceGompertz"]
m = c.fit(c.data())
S = m._lr_searches()
crit_new = critical_value(1e-10, "lower")
crit_old = 40.466657914936384
t = 4.0
psi = lambda th: float(m.dist.sf(t, *th))
nh = R.reference_nll(S)[1]
for name, v in (
    ("before", 0.24843842860583645),
    ("after", 0.2493773922445072),
):
    d, at = R.psi_deviance(S, psi, v, nll_hat=nh)
    print(
        name,
        v,
        "D=",
        repr(d),
        "D-crit_new=",
        d - crit_new,
        "D-crit_old=",
        d - crit_old,
        at,
    )
best, th, d = R.psi_extreme(S, psi, crit_new, -1, nll_hat=nh)
print("extreme at crit_new", repr(best), th, d)
best, th, d = R.psi_extreme(S, psi, crit_old, -1, nll_hat=nh)
print("extreme at crit_old", repr(best), th, d)
print(
    "library after:",
    m.cb([t], alpha_ci=1e-10, bound="lower", on="sf", method="lr"),
)

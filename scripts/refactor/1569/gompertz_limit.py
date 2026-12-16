# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
import sys

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/refactor")
import lr_reference as R
import numpy as np
from scipy.optimize import brentq, minimize_scalar

import surpyval as surv
from surpyval._likelihood_ratio.search import critical_value
from surpyval.tests.conformance import registry as reg

c = reg.CASE_BY_NAME["ConformanceGompertz"]
d = c.data()
m = c.fit(d)
S = m._lr_searches()
nh = R.reference_nll(S)[1]
print(
    m.dist.name,
    m.params,
    {k: (np.asarray(v)[:12] if v is not None else None) for k, v in d.items()},
)
prob = S._lr_problem()
# deviance along the valley nu*b = lam fixed, nu -> large
for lam in (0.3, 0.347, 0.4):
    print(
        lam,
        [
            round(2 * (prob.full_neg_ll(np.array([nu, lam / nu])) - nh), 6)
            for nu in (1e3, 1e5, 1e7, 1e9)
        ],
    )
# exponential limit: D_exp(lam) = 2*(nll_gompertz(nu->inf, lam/nu) - nh); use nu=1e9
Dl = lambda lam: 2 * (prob.full_neg_ll(np.array([1e9, lam / 1e9])) - nh)
r = minimize_scalar(
    Dl, bounds=(0.05, 2), method="bounded", options={"xatol": 1e-12}
)
print("limit min D", r.fun, "at", r.x)
for crit, side in (
    (critical_value(1e-10, "lower"), "one-sided new"),
    (40.466657914936384, "one-sided old"),
):
    hi = brentq(lambda l: Dl(l) - crit, r.x, 5, xtol=1e-14)
    print(side, "lam_hi", hi, "sf(4)=", np.exp(-4 * hi))

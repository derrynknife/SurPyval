"""What the look for another branch costs, and which ends it changes."""

import warnings, time, numpy as np, surpyval as sp
from surpyval.tests.conformance.registry_cases import joint_data
from surpyval.tests.conformance.registry_fixtures import joint_causes_data
from surpyval.univariate.joint import _newton as N, _bounds as B

warnings.simplefilter("ignore")
print(N.__file__)
cs = {
    "value": (sp.WeibullJointPH, joint_data),
    "aft": (sp.WeibullJointAFT, joint_data),
    "slope": (sp.JointPH(sp.Weibull, link="slope"), joint_data),
    "area": (sp.JointPH(sp.Weibull, link="cumulative"), joint_data),
    "fading": (
        sp.JointPH(
            sp.Weibull, link="cumulative", weight=("exponential", 180.0)
        ),
        joint_data,
    ),
    "diagonal": (
        sp.JointPH(sp.Weibull, random_effects="diagonal"),
        joint_data,
    ),
    "causes": (sp.WeibullJointPH, joint_causes_data),
}
look = N._no_other_branch
asked = [0]


def counted(space, P, at, value, c):
    f0 = N.Space.F
    n = [0]

    def F(s, z):
        n[0] += 1
        return f0(s, z)

    N.Space.F = F
    try:
        return look(space, P, at, value, c)
    finally:
        N.Space.F = f0
        asked.append(n[0])


for nm, (F, D) in cs.items():
    m = F.fit(**D())
    m.param_cb(m.parameter_names[0], method="lr")
    from scipy.stats import chi2
    from surpyval.univariate.joint._newton import bounds

    r = []
    best = m.__dict__["_lr_newton"][1]
    if not hasattr(best, "best"):
        print(nm, "no space", best)
        continue
    best = best.best
    for on in (False, True):
        N._no_other_branch = counted if on else (lambda *a: None)
        asked.clear()
        t = time.time()
        g = {}
        for p in m.parameter_names:
            for way in (-1, 1):
                try:
                    g[p, way] = bounds(m, p, chi2.ppf(0.95, 1), (way,), best)[
                        0
                    ]
                except N.NotFound as e:
                    g[p, way] = str(e)
        r.append((g, round(time.time() - t, 1), list(asked)))
    a, b = r
    ch = [
        (k, a[0][k], b[0][k])
        for k in a[0]
        if a[0][k] != b[0][k]
        and not (
            isinstance(b[0][k], float)
            and isinstance(a[0][k], float)
            and abs(a[0][k] - b[0][k]) < 1e-7 * abs(a[0][k])
        )
    ]
    print(
        nm,
        "seconds off/on",
        a[1],
        b[1],
        "found",
        sum(not isinstance(v, str) for v in b[0].values()),
        "of",
        len(b[0]),
        "looked at",
        sum(v > 0 for v in b[2]),
        "changed",
        ch,
        flush=True,
    )

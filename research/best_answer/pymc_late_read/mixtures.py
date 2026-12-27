"""Regressions and mixtures of surpyval.pymc against reference.py:
python mixtures.py OUT"""

import pickle
import sys
import warnings

import numpy as np

warnings.simplefilter("ignore")
import mpmath as mp
import pytensor
import pytensor.tensor as pt
import reference as R
from families import E, LATE, ORD, SAYS, U, dataset, rng, turned

import surpyval as sp
from surpyval.pymc import log_likelihood, mixture_log_likelihood

out = {}
# rows' own parameters under the covariate z, phi = exp(b z)
REG = {
    ("PH", "Weibull"): lambda a, b, g, z: (a * mp.exp(-g * z / b), b),
    ("PH", "Gumbel"): lambda m, s, g, z: (m - s * g * z, s),
    ("PH", "Gompertz"): lambda a, b, g, z: (a, b * mp.exp(g * z)),
    ("AFT", "Weibull"): lambda a, b, g, z: (a * mp.exp(-g * z), b),
    ("AFT", "Gompertz"): lambda a, b, g, z: (
        a * mp.exp(g * z),
        b * mp.exp(g * z),
    ),
    ("AFT", "Normal"): lambda m, s, g, z: (
        m * mp.exp(-g * z),
        s * mp.exp(-g * z),
    ),
    ("AFT", "LogNormal"): lambda m, s, g, z: (m - g * z, s),
}
DRAW = {
    "Weibull": lambda: (U(3, 7), E(0.6, 60)),
    "Gumbel": lambda: (U(3, 7), E(0.05, 3)),
    "Gompertz": lambda: (U(0.05, 3), E(1e-6, 0.1)),
    "Normal": lambda: (U(3, 7), E(0.01, 3)),
    "LogNormal": lambda: (U(1, 2), E(0.002, 1)),
}


def run(key, term, v, pts, ref):
    f = pytensor.function(v, [term, *pytensor.grad(term, v)])
    for p in pts:
        try:
            want = R.with_slopes(ref, p)
        except (ValueError, ZeroDivisionError):
            continue
        out[key[0], key[1], p] = (
            want,
            [float(g) for g in f(*[float(q) for q in p])],
        )
    print(key, flush=True)


for (kind, name), own in REG.items():
    dist = getattr(sp, name)
    fit = getattr(sp, kind)(dist)
    v = [pt.dscalar(q) for q in [*dist.parameter_names, "coef_0"]]
    for tag, rows in {
        "ordinary": ORD,
        "sure late": ORD + list(LATE.values()),
        "late": ORD + list(SAYS.values()),
    }.items():
        z = np.round(np.linspace(-1, 1, len(rows)), 2)
        pts = [(*DRAW[name](), U(-0.5, 0.5)) for _ in range(30)]
        term = log_likelihood(
            fit,
            **dataset(rows),
            Z=z[:, None],
            **dict(zip([*dist.parameter_names, "coef_0"], v)),
        )
        run(
            (f"{kind} {name}", tag),
            term,
            v,
            pts,
            lambda q: sum(
                R.log_lik(name, [r], own(*q, mp.mpf(float(zi))))
                for r, zi in zip(rows, z)
            ),
        )
for name in ("Weibull", "Gumbel", "Gompertz", "Normal", "LogNormal"):
    dist = getattr(sp, name)
    a, b = dist.parameter_names
    v = [pt.dscalar(q) for q in ("w", "a1", "a2", "b1", "b2")]
    early = (
        [turned(name, r) for r in [*LATE.values(), *SAYS.values()]]
        if name in ("Normal", "LogNormal")
        else None
    )
    for tag, rows in {
        "ordinary": ORD,
        "sure late": ORD + list(LATE.values()),
        "late": ORD + list(SAYS.values()),
        "early": early and ORD + early,
    }.items():
        if not rows:
            continue
        pts = []
        for _ in range(40):
            (p1, q1), (p2, q2) = DRAW[name](), DRAW[name]()
            pts.append((U(0.05, 0.95), p1, p2, q1, q2))
        term = mixture_log_likelihood(
            dist,
            **dataset(rows),
            weights=pt.stack([v[0], 1 - v[0]]),
            **{a: pt.stack(v[1:3]), b: pt.stack(v[3:5])},
        )
        run(
            (f"mixture {name}", tag),
            term,
            v,
            pts,
            lambda q: R.log_lik(
                name,
                rows,
                [(q[1], q[3]), (q[2], q[4])],
                weights=[q[0], 1 - q[0]],
            ),
        )
pickle.dump(out, open(sys.argv[1], "wb"))

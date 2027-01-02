"""One peak on any censoring? The linear programme of README.md, "Computed, not
proven", for the Gamma: python one_peak.py KINDS SHAPE ... with KINDS some of
e (exact), r (running), l (found failed), i (interval)."""

import sys

from gamma_rows import *  # noqa: F403

kinds = sys.argv[1]
for k in map(float, sys.argv[2:]):
    A, lab = table(k, kinds)
    B = scaled(k, A)
    ok = np.all(np.isfinite(B), 1) & (np.abs(B).sum(1) > 1e-9)
    B = B[ok]
    lab = [l for l, o in zip(lab, ok) if o]
    B /= np.abs(B).sum(1)[:, None]
    best = (-9,)
    for d in np.tan(np.linspace(-1.5, 1.5, 31)):
        c = (B[:, 4] + 2 * d * B[:, 3] + d * d * B[:, 2]) / (1 + d * d)
        r = linprog(
            -c,
            A_eq=np.vstack([B[:, 0], B[:, 1], np.ones(len(c))]),
            b_eq=[0, 0, 1],
            method="highs",
            options=dict(
                primal_feasibility_tolerance=1e-10,
                dual_feasibility_tolerance=1e-10,
            ),
        )
        if r.status == 0 and -r.fun > best[0]:
            best = (
                -r.fun,
                float(d),
                [
                    (
                        lab[i][0],
                        *(round(float(v), 4) for v in lab[i][1:]),
                        round(float(r.x[i]), 5),
                    )
                    for i in np.nonzero(r.x > 1e-9)[0]
                ],
            )
    print(kinds, "k", k, "max %.3e" % best[0], best[1:], flush=True)

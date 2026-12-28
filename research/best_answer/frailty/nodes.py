"""Where the 30 Gauss-Hermite nodes of the lognormal frailty's integral begin
to matter: the fit's log-likelihood and its variance with 30, 60 and 120 nodes
beside those of the proof's own rule.

The designs and seeds were fixed before the first run.

    python nodes.py
"""

import warnings

import numpy as np
from scipy.optimize import minimize_scalar

import surpyval as sp
from surpyval.univariate.regression.frailty import (
    _on_request,
    _other_variance_proof,
    families,
)
from surpyval.univariate.regression.frailty.frailty_fitter import (
    FrailtyFitter,
)

THETAS = (0.3, 1.0, 2.0, 4.0, 8.0, 16.0)


def sample(theta, size, seed):
    rng = np.random.default_rng([2026122602, int(10 * theta), size, seed])
    g = np.repeat(np.arange(20), size)
    u = np.exp(rng.normal(0, np.sqrt(theta), 20))[g]
    x = 10 * (rng.exponential(1, g.size) / u) ** 0.5
    end = np.quantile(x, 0.8)
    return np.minimum(x, end), (x > end).astype(int), g


def main():
    warnings.simplefilter("ignore")
    fitter = FrailtyFitter.create(sp.Weibull, "lognormal")
    print("theta size fits | largest error in log-likelihood 30 60 120 |")
    print("   largest shift of theta, % 30 60 120")
    for theta in THETAS:
        for size in (2, 5):
            errors, shifts, tried, at = [], [], 0, []
            for seed in range(4):
                x, c, g = sample(theta, size, seed)
                model = fitter.fit(x, c=c, groups=g)
                if model.theta == 0:
                    continue
                tried += 1
                at.append(model.theta)
                layout = _on_request._layout_of(model)
                A, phi = layout.atoms, layout.to_phi()
                profile = _other_variance_proof._Profile(A, "lognormal", phi)

                def value(p, t, nodes):
                    """The log-likelihood by a rule of so many nodes, or by
                    the proof's."""
                    if nodes is None:
                        return profile.terms(p, 1 / t)[0]
                    e = np.exp(A.Y @ p + A.offset)
                    H = np.add.reduceat(e, A.starts)
                    logs = families.lognormal_log_integral(
                        A.D, H, t, n_nodes=nodes
                    )
                    b = p[A.shape_at]
                    return p @ A.linear + np.log(b) @ A.shape_n + logs.sum()

                true = value(phi, model.theta, None)
                errors.append(
                    [
                        abs(value(phi, model.theta, n) - true)
                        for n in (30, 60, 120)
                    ]
                )

                def best(nodes):
                    """The variance with the highest value by that rule, the
                    other parameters at the best of the proof's rule."""

                    def f(s):
                        t = float(np.exp(s))
                        p = profile.solve(1 / t, phi)
                        return -value(p, t, nodes)

                    near = np.log(model.theta)
                    return np.exp(
                        minimize_scalar(
                            f,
                            bounds=(near - 0.7, near + 0.7),
                            method="bounded",
                            options={"xatol": 1e-7},
                        ).x
                    )

                right = best(None)
                shifts.append(
                    [100 * abs(best(n) / right - 1) for n in (30, 60, 120)]
                )
            e, s = np.max(errors, axis=0), np.max(shifts, axis=0)
            print(
                theta,
                size,
                tried,
                f"fitted {min(at):.2f}-{max(at):.2f}",
                "|",
                *(f"{v:.1e}" for v in e),
                "|",
                *(f"{v:.2g}" for v in s),
                flush=True,
            )


if __name__ == "__main__":
    main()

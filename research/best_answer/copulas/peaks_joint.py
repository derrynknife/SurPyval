"""Two peaks of margins and copula fitted together: small samples of exact
rows with two Weibull margins and a Clayton copula, from many starts.

    python peaks_joint.py SEED SAMPLES
"""

import sys

import numpy as np
from check_joint import loglik
from scipy.optimize import minimize


def climb(y, p):
    def f(p):
        if not -9 < p[4] < 9:
            return 1e6
        v = loglik("Clayton", p[:4], y, np.exp(p[4]))
        return -v if np.isfinite(v) else 1e6

    for _ in range(3):
        found = minimize(
            f,
            p,
            method="Nelder-Mead",
            options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 6000},
        )
        p = found.x
    if p[4] < -8:
        # At independence, a member of the family: a peak where the likelihood
        # falls with theta, the margins at their own best (they are apart)
        q = p.copy()
        here = []
        for t in (1e-5, 1e-3):
            q[4] = np.log(t)
            here.append(-f(q))
        return here[0], np.r_[p[:4], -np.inf], here[1] < here[0] - 1e-6
    h = 1e-3
    E = h * np.eye(5)
    H = np.array(
        [
            [
                f(p + a + b) - f(p + a - b) - f(p - a + b) + f(p - a - b)
                for a in E
            ]
            for b in E
        ]
    ) / (4 * h * h)
    g = np.array([f(p + a) - f(p - a) for a in E]) / (2 * h)
    peak = np.linalg.eigvalsh(H)[0] > 1e-3 and np.abs(g).max() < 1e-4
    return -found.fun, p, peak


def main(seed, samples):
    rng = np.random.default_rng(seed)
    np.seterr(all="ignore")
    for _ in range(samples):
        # (rows in one order but for one of them)
        y = np.log(rng.weibull(1.5, size=(7, 1))) * np.ones(2)
        y = y + rng.choice([0.05, 0.15, 0.3]) * rng.normal(size=y.shape)
        y[0] = np.log(rng.weibull(1.5, size=2))
        y = np.round(y, 2)
        tops = []
        for t in (-2.0, 1.0, 3.0):
            s = y.std(axis=0) * rng.uniform(0.4, 1.2, 2)
            v, p, peak = climb(
                y, np.r_[y.mean(axis=0) + 0.5 * s, np.log(s), t]
            )
            if peak and not any(abs(v - w) < 1e-5 for w, _ in tops):
                tops.append((v, p))
        if len(tops) > 1:
            print("log lives", y.tolist(), flush=True)
            for v, p in sorted(tops, key=lambda z: -z[0]):
                print(
                    f"   {v:.5f}  mu {p[:2].round(3)} sigma "
                    f"{np.exp(p[2:4]).round(3)} theta {np.exp(p[4]):.4f}",
                    flush=True,
                )


if __name__ == "__main__":
    main(int(sys.argv[1]), int(sys.argv[2]))

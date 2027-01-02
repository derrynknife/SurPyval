import numpy as np, sys
from scipy.optimize import minimize


# rows: kind, k (or a,b), z ; S(k|z)=1/(1+phi*(e^{H}-1)), H=e^a k^b, phi=e^{beta z}
def nll(v, k0, k1, z):
    a, lb, be = v
    b = np.exp(np.clip(lb, -8, 4))

    def lO(k):  # log odds of failure by k
        with np.errstate(all="ignore"):
            H = np.exp(np.clip(a + b * np.log(k), -700, 600))
            return (
                np.where(
                    H < 1e-8,
                    np.log(np.maximum(H, 1e-300)),
                    np.where(H > 30, H, np.log(np.expm1(np.minimum(H, 31)))),
                )
                + be * z
            )

    u1 = np.where(k0 > 0, lO(np.maximum(k0, 1e-9)), -np.inf)
    u2 = np.where(np.isinf(k1), np.inf, lO(np.where(np.isinf(k1), 1, k1)))
    # log(expit(u2)-expit(u1)) = log expit(u2)+log expit(-u1)+log(1-exp(u1-u2))
    with np.errstate(all="ignore"):
        r = (
            -np.logaddexp(0, -u2)
            - np.logaddexp(0, u1)
            + np.log(-np.expm1(np.minimum(u1 - u2, -1e-300)))
        )
    s = -np.sum(r)
    return s if np.isfinite(s) else 1e10


def peaks(k0, k1, z, rng, n=25):
    out = []
    for _ in range(n):
        s = np.array(
            [rng.uniform(-6, 1), rng.uniform(-1.5, 2), rng.normal(0, 3)]
        )
        r = minimize(
            nll,
            s,
            args=(k0, k1, z),
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000),
        )
        r = minimize(
            nll,
            r.x,
            args=(k0, k1, z),
            method="Nelder-Mead",
            options=dict(xatol=1e-9, fatol=1e-12, maxiter=4000),
        )
        if r.fun < 1e9 and np.all(np.abs(r.x) < [25, 3.5, 25]):
            if not any(np.linalg.norm(r.x - o[1]) < 1e-2 for o in out):
                out.append((r.fun, r.x))
    return sorted(out, key=lambda t: t[0])


if __name__ == "__main__":
    import time

    seed = int(sys.argv[1])
    rng = np.random.default_rng([11, seed])
    t0 = time.time()
    c = 0
    f = 0
    while time.time() - t0 < 100:
        n = int(rng.integers(4, 9))
        z = (
            rng.choice([0.0, 1.0], n)
            if seed % 2
            else np.round(rng.normal(size=n) * 2, 1)
        )
        k = rng.integers(1, 9, n).astype(float)
        kind = rng.choice([0, 0, 0, 1, -1], n)
        k0 = np.where(kind == 0, k - 1, np.where(kind == 1, k, 0))
        k1 = np.where(kind == 1, np.inf, k)
        p = peaks(k0, k1, z, rng, 8)
        c += 1
        if len(p) > 1 and p[1][0] - p[0][0] > 1e-4:
            f += 1
            print(
                f"n={n} kind={kind.tolist()} k={k.tolist()} z={z.tolist()}",
                [(round(a, 5), np.round(b, 3).tolist()) for a, b in p[:3]],
                flush=True,
            )
            if f > 4:
                break
    print(seed, c, "samples", f)

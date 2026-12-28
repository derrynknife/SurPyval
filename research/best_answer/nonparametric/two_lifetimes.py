import numpy as np, warnings, time, sys, collections
from fractions import Fraction as Fr
from surpyval.multivariate import BivariateTurnbull

warnings.simplefilter("ignore")
rng = np.random.default_rng(int(sys.argv[1]))
t = time.time()
c = collections.Counter()
worst = -9
wg = 0
while time.time() - t < 30:
    N = int(rng.integers(2, 40))
    T = int(rng.integers(2, 8))
    a = rng.integers(0, T, (N, 2)).astype(float)
    w = rng.integers(0, 4, (N, 2))
    b = a + w
    cc = np.where(w == 0, 0, 2)
    r = rng.random((N, 2))
    cc[(r < 0.15)] = 1
    l = r > 0.88
    cc[l] = -1
    x = np.where(cc == -1, b + 1, a)
    n = rng.integers(1, 6, N)
    m = BivariateTurnbull.fit(x, c=cc, xl=a, xr=b, n=n)
    lo = np.where(cc == -1, -np.inf, a)
    hi = np.where(cc == 1, np.inf, np.where(cc == -1, b + 1, b))
    # every cell: points and open gaps
    p1 = np.arange(-1, 2 * T + 8) / 2.0

    def inside(d):
        return ((lo[:, d, None] < p1) & (p1 <= hi[:, d, None])) | (
            (lo[:, d, None] == hi[:, d, None]) & (p1 == lo[:, d, None])
        )

    A = (inside(0)[:, :, None] & inside(1)[:, None, :]).reshape(N, -1)
    A = np.unique(A[:, A.any(0)], axis=1).astype(float)
    P = rng.dirichlet(np.ones(A.shape[1]), 3)
    for _ in range(300):
        P = P * ((n / (P @ A.T)) @ A) / n.sum()
    L = np.log(P @ A.T) @ n
    a0, b0 = m.rectangles[..., 0], m.rectangles[..., 1]
    H = ((m.lower[:, None] <= a0) & (b0 <= m.upper[:, None])).all(2)
    # exact arithmetic certificate over every cell
    ps = [Fr(float(v)) for v in m.mass]
    tot = sum(ps)
    u = [sum((v for v, h in zip(ps, row) if h), Fr(0)) / tot for row in H]
    if N < 14:
        D = max(
            sum(Fr(int(n[i])) / u[i] for i in np.flatnonzero(A[:, k]))
            for k in range(A.shape[1])
        )
        ex = float(D - int(n.sum()))
        assert m.maximum != "verified" or ex <= m.maximum_gap, (
            ex,
            m.maximum_gap,
        )
        c["exact"] += 1
        wg = max(wg, ex)
    mine = np.log([float(v) for v in u]) @ n
    c[m.maximum, m.unique] += 1
    if m.maximum == "verified":
        worst = max(worst, L.max() - mine - m.maximum_gap)
    assert L.max() <= mine + (m.maximum_gap or 1e9) + 1e-9
print(
    dict(c), "most a search beat the ceiling", worst, "largest exact gap", wg
)

"""Is there one best answer with windows open to the right?

Theorem 26 of docs/proofs/nonparametric.rst says so from the ends that the rows
join. Held here to the linear programs over all the best answers (in the
steps of the cumulative hazard), on small random rows.

    python one_answer.py SEED SAMPLES
"""

import sys
from collections import Counter

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from surpyval.univariate.nonparametric import _npmle_proof as P

NEAR = 1e-7


def rows_of(rng):
    K, m = int(rng.integers(2, 7)), int(rng.integers(1, 7))
    w = np.where(rng.random(m) < 0.5, 0, rng.integers(0, K, m))
    a = np.array([rng.integers(v, K) for v in w])
    b = np.array([K - 1 if rng.random() < 0.3 else rng.integers(v, K) for v in a])
    k = np.arange(K)
    S = (a[:, None] <= k) & (k <= b[:, None])
    W = w[:, None] <= k
    keep = [
        j
        for j in range(K)
        if S[:, j].any()
        and not any(
            (S[:, j] == S[:, i]).all() and (W[:, j] == W[:, i]).all()
            for i in range(j)
        )
    ]
    # (merged pieces stay runs, as those left out are in no support, or the
    # same as a neighbour)
    return S[:, keep], W[:, keep], rng.integers(1, 4, m).astype(float)


def best(S, W, n):
    """Masses, by the EM and then Newton's method, and their slopes."""
    K = S.shape[1]
    lo, hi = S.argmax(1), K - 1 - S[:, ::-1].argmax(1)
    wl = W.argmax(1)
    rows = P.Rows(lo, hi, wl, np.full(len(n), K - 1), n, K)
    p = np.full(K, 1.0 / K)
    for _ in range(300):
        D = (n / (S @ p)) @ S - (n / (W @ p)) @ W
        p = np.maximum(p * (1 + D / np.sum(n / (W @ p))), 0)
        p /= p.sum()
    p = P._polish_left(rows, p)
    return rows, p, (n / (S @ p)) @ S - (n / (W @ p)) @ W


def one_by_the_ends(rows, p, D):
    top = int(rows.lo.max())
    known = rows.hi < top
    k = np.arange(top)
    off = k[D[:top] < -NEAR]
    level = k[(D[:top] >= -NEAR) & (p[:top] < NEAR)]
    a = np.r_[rows.lo[known], rows.hi[known] + 1, off, off + 1, level]
    b = np.r_[rows.hi[known] + 1, rows.lo[known], off + 1, off, level + 1]
    ends = coo_matrix((np.ones(len(a)), (a, b)), shape=(top + 1, top + 1))
    return connected_components(ends, connection="strong")[0] == 1


def one_by_programs(rows, p):
    """The widest that a step of the cumulative hazard can be from its value
    at ``p``, among all that share what the best answers do (the steps are
    then 0 or more, and enter in straight lines)."""
    top = int(rows.lo.max())
    after = np.cumsum(p[::-1])[::-1]
    u = -np.log(after[1 : top + 1] / after[:top])
    k = np.arange(top)
    known = rows.hi < top
    A = (rows.lo[known, None] <= k) & (k <= rows.hi[known, None])
    c = rows.n @ ((rows.wl[:, None] <= k) & (k < rows.lo[:, None]))
    A = np.vstack([A, c / max(c.max(initial=0), 1)])
    wide = 0.0
    for j in range(top):
        for sign in (1, -1):
            aim = np.zeros(top)
            aim[j] = sign
            found = linprog(aim, A_eq=A, b_eq=A @ u, bounds=(0, None))
            if found.status == 3:
                return np.inf
            if found.status == 0:
                wide = max(wide, abs(found.x[j] - u[j]))
    return wide


if __name__ == "__main__":
    rng = np.random.default_rng(int(sys.argv[1]))
    seen = Counter()
    for _ in range(int(sys.argv[2])):
        S, W, n = rows_of(rng)
        rows, p, D = best(S, W, n)
        exists, _ = P.has_maximum(*rows)
        if not exists:
            seen["no best answer"] += 1
            continue
        near = max(D.max(), np.abs(D[p > NEAR]).max())
        unsure = ((p > 1e-9) & (p < 1e-4)) | ((D < -1e-9) & (D > -1e-4))
        if not near < 1e-7 or unsure.any():
            seen["not settled"] += 1
            continue
        wide = one_by_programs(rows, p)
        ends = one_by_the_ends(rows, p, D)
        if 1e-6 < wide < 1e-3:
            seen["program unsure"] += 1
            continue
        gap = P.has_maximum(*rows)[1].startswith("and")
        seen[f"ends say one: {ends}, programs: {wide < 1e-6}, gap: {gap}"] += 1
        if ends != (wide < 1e-6):
            print(exists, S.astype(int), W.astype(int), n, p, D, wide, sep="\n")
    print(dict(seen))

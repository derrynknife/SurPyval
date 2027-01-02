"""Panel fits of the shapes that are proven: random data, what the fit says,
and whether a separate search finds anything higher."""

import sys, time, warnings, collections
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from surpyval import PanelMultiState as M, PanelMultiStateRegression as MR
from surpyval.utils.no_maximum import NoFiniteMaximumError, fit_anyway

warnings.simplefilter("ignore")
seed, N = int(sys.argv[1]), int(sys.argv[2])
rng = np.random.default_rng(seed)
said = collections.Counter()
fits = []
proofs = []
SHAPES = {
    "star": ({"a": ["d", "w"]}, "adw"),
    "two stars": ({"a": ["d", "w"], "b": ["d"]}, "abdw"),
    "back": ({"a": ["b"], "b": ["a"]}, "ab"),
    "chain": ({"a": ["b"], "b": ["d"]}, "abd"),
    "past": ({"a": ["b", "d"], "b": ["d"]}, "abd"),
    "ill": ({"a": ["b", "d"], "b": ["a", "d"]}, "abd"),
}
real = M._proven_gap


def timed(self, lik):
    t = time.perf_counter()
    out = real(self, lik)
    proofs.append(time.perf_counter() - t)
    return out


M._proven_gap = timed
MR._proven_gap = timed
for it in range(N):
    shape = list(SHAPES)[int(rng.integers(5))]
    tr, st = SHAPES[shape]
    K = len(st)
    units = int(rng.integers(2, 25))
    p = int(rng.integers(0, 2))
    equal = rng.random() < 0.5
    pairs = [(st.index(a), st.index(b)) for a in tr for b in tr[a]]
    q = rng.exponential(1, len(pairs)) * rng.choice([0.3, 1, 3])
    beta = rng.normal(0, 0.5, len(pairs))
    rows = []
    for u in range(units):
        z = rng.normal()
        s = int(rng.integers(len(tr)))
        t = 0.0
        rows.append((t, s, u, z))
        for _ in range(int(rng.integers(1, 6))):
            dt = (
                0.5
                if equal
                else rng.choice([0.25, 0.5, 1.0, rng.exponential(0.7) + 0.01])
            )
            Q = np.zeros((K, K))
            for (a, b), v, c in zip(pairs, q, beta):
                Q[a, b] = v * np.exp(c * z * p)
            np.fill_diagonal(Q, -Q.sum(1))
            s = int(rng.choice(K, p=expm(Q * dt)[s] / expm(Q * dt)[s].sum()))
            t += dt
            rows.append((t, s, u, z))
    x, s, i, z = map(np.array, zip(*rows))
    lab = np.array(list(st))[s]
    kw = dict(transitions=[(a, b) for a in tr for b in tr[a]])
    try:
        t0 = time.perf_counter()
        m = (
            M.fit(x, lab, i, **kw)
            if p == 0
            else MR.fit(x, z[:, None], lab, i, **kw)
        )
        fits.append(time.perf_counter() - t0)
    except NoFiniteMaximumError as err:
        said[(shape, p, equal, "refused")] += 1
        with fit_anyway():
            m = (
                M.fit(x, lab, i, **kw)
                if p == 0
                else MR.fit(x, z[:, None], lab, i, **kw)
            )
        # The refusal is right only if every best point of a box is on its
        # upper side: rates of 0 are inside
        if p == 0:
            lik = m._likelihood()
            own = np.random.default_rng([seed, it])
            H = len(pairs)
            r = [
                minimize(
                    lik.fun,
                    own.normal(0, 1.5, H),
                    jac=lik.jac,
                    bounds=[(-40, 4)] * H,
                    method="L-BFGS-B",
                )
                for _ in range(6)
            ]
            f = min(v.fun for v in r)
            if any(v.fun < f + 1e-7 and v.x.max() < 3.9 for v in r):
                print(
                    "WRONGLY REFUSED?",
                    it,
                    shape,
                    [(v.fun, v.x) for v in r][:3],
                    str(err)[:90],
                )
        continue
    except ValueError as err:
        said[(shape, p, str(err)[:50])] += 1
        continue
    said[(shape, p, equal, m.maximum)] += 1
    if m.maximum == "unverified":
        print("UNVERIFIED", it, shape, p, m._theta)
    if m.maximum != "verified":
        continue
    lik = m._likelihood()
    th = m._theta
    own = np.random.default_rng([seed, it])
    best = min(
        minimize(
            lik.fun, own.normal(0, 1.5, th.size), jac=lik.jac, method="BFGS"
        ).fun
        for _ in range(3)
    )
    if m.neg_ll() - best > m.maximum_gap + 1e-7:
        print("HIGHER", it, shape, p, m.neg_ll() - best)
for k in sorted(said, key=str):
    print(k, said[k])
print("fit ms", 1e3 * np.median(fits), "proof ms", 1e3 * np.median(proofs))

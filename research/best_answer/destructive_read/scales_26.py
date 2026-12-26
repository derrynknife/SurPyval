import numpy as np, surpyval as sp, warnings
from surpyval.degradation._destructive_proof import exists

warnings.simplefilter("ignore")
W = sp.Weibull
sets = {
    "on a path": ([1, 2, 3, 4], [10, 8, 6, 4], [0, 0, 0, 0]),
    "path, 0 at the end": ([1, 2, 3, 3], [4, 2, 0.5, 0.1], [0, 0, -1, -1]),
    "path, 1 time exact, held": ([1, 2, 3], [4, 2, 3], [0, 1, -1]),
    "turn": ([1, 2, 2, 3], [6, 4, 5, 3], [-1, 0, 0, 1]),
    "turn up only": ([1, 1, 2, 3], [6, 5, 4, 7], [0, 0, 1, 1]),
    "below": (
        [1, 1, 1, 2, 2, 2, 3],
        [10, 9, 11, 4.2, 3.6, 5, 1],
        [0] * 6 + [-1],
    ),
    "one": ([1, 1, 1, 2, 2, 2, 3], [10, 9, 11, 6, 5.5, 7, 4], [0] * 6 + [-1]),
    "one, first end": (
        [3, 3, 3, 2, 2, 2, 1],
        [10, 9, 11, 6, 5.5, 7, 4],
        [0] * 6 + [-1],
    ),
    "no end": ([1, 1, 2, 3, 3], [10, 9, 6, 4, 5], [0, 0, -1, 0, 1]),
    "both": ([1, 2, 2, 2, 3], [12, 4, 6, 7, 9], [-1, 0, 0, 0, -1]),
}
for n, (x, y, c) in sets.items():
    r = {}
    for a in (1, 1e-18, 1e-9, 1e9, 1e18, 1 / 3):
        for b in (1, 1e-200, 1e-12, 1e12, 1e200):
            for sh in (0, 1000.0):
                if sh and a != 1:
                    continue
                X = np.array(x, float) * a + sh
                try:
                    v = exists(
                        W, "linear", X, X, np.array(y, float) * b, np.array(c)
                    )
                except Exception as e:
                    v = type(e).__name__ + str(e)[:50]
                r.setdefault(v, []).append((a, b, sh))
    print(n, {k: (len(v), v[:4]) for k, v in r.items()})

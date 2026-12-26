import warnings

import numpy as np

from surpyval.recurrent import RecurrentCoxFrailty


def sample(seed, items, few):
    """`few` items with many events each, and the others with none, all
    watched to age 100."""
    rng = np.random.default_rng(seed)
    x, i, c = [], [], []
    for item in range(items):
        n = int(rng.integers(8, 16)) if item < few else 0
        x += [*np.sort(rng.uniform(1, 99, n)).round(2), 100.0]
        i += [item] * (n + 1)
        c += [0] * n + [1]
    Z = np.array(i)[:, None] % 2.0 if few > 1 else np.zeros((len(i), 0))
    return np.array(x), Z, np.array(i), np.array(c)


for seed, items, few in ((1, 60, 2), (2, 90, 2), (3, 120, 3)):
    x, Z, i, c = sample(seed, items, few)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = RecurrentCoxFrailty.fit(x, Z, i=i, c=c)
    print(f"seed {seed}: fit theta {fit.theta:.2f}, {fit.maximum},",
          f"log-likelihood {-fit._neg_ll:.6f}")
    for theta in (100, 200, 400, 800, 1600):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            at = RecurrentCoxFrailty.fit(x, Z, i=i, c=c, theta=theta)
        print(f"    theta {theta:5d} given: {-at._neg_ll:.6f}")

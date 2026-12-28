"""Buckley-James fits to 200 units with no exact root beside them."""
import collections, warnings
import numpy as np
import surpyval as sp
from surpyval.univariate.regression._measure_proof import root_beside

warnings.simplefilter("ignore")
count, shown = collections.Counter(), []
for seed in range(60):
    rng = np.random.default_rng(seed)
    n = 200
    Z = rng.normal(size=(n, 2))
    t = np.exp(Z @ [0.5, -0.3] + rng.normal(size=n))
    end = rng.exponential(3, n)
    x, c = np.minimum(t, end), (t > end).astype(int)
    model = sp.BuckleyJames.fit(x, Z, c=c)
    root = root_beside(model)
    count[root.there, model.converged] += 1
    if model.converged and not root.there:
        shown.append((seed, model.n_iter, model.beta, root.away))
print("(root beside the fit, converged):", dict(count))
for seed, rounds, beta, away in shown:
    print(seed, rounds, beta.round(5), f"{away:.2g}")

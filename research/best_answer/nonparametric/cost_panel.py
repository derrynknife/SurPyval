import numpy as np, time, sys, warnings
from surpyval.recurrent.panel_count import *
from surpyval.recurrent import panel_count as pc
from surpyval.recurrent._panel_proof import *

warnings.simplefilter("ignore")


def sim(rng, m, p, grid=None, over=1.0):
    x = []
    n = []
    i = []
    Z = []
    b = np.linspace(-0.5, 0.8, p) if p else 0
    for u in range(m):
        k = rng.integers(1, 6)
        t = np.sort(rng.uniform(1, 20, k))
        if grid:
            t = np.unique(np.ceil(t / grid) * grid)
        z = rng.normal(size=p) if p else None
        r = np.exp(z @ b if p else 0) * rng.gamma(over) / over
        c = rng.poisson(np.diff(np.r_[0, t**1.3 * 0.3]) * r)
        x += list(t)
        n += list(c)
        i += [u] * len(t)
        if p:
            Z += [z] * len(t)
    return np.array(x), np.array(n), np.array(i), np.array(Z)


if __name__ == "__main__":
    for p in (0, 1, 3):
        for m in (5, 30, 200, 600):
            for grid in (None, 2.0):
                rng = np.random.default_rng([m, p])
                x, n, i, Z = sim(rng, max(m, 4 * p), p, grid)
                for how in ("pseudo", "MLE"):
                    t = time.perf_counter()
                    try:
                        f = (
                            PanelCountMCF.fit(x, n, i=i, how=how)
                            if not p
                            else PanelCountRegression.fit(
                                x, Z, n, i=i, how=how
                            )
                        )
                    except ValueError as e:
                        print("refused", m, p, str(e)[:60])
                        continue
                    t1 = time.perf_counter()
                    if p:
                        b, l, g = regression_proof(
                            f._panel, how, f.params, f.baseline_hat
                        )
                    else:
                        l, g = mean_proof(f._panel, how, f.mcf_hat)
                        b = 0
                    t2 = time.perf_counter()
                    print(
                        p,
                        m,
                        grid,
                        how,
                        f"L{f._panel.grid.size} fit {1e3*(t1-t):.1f} proof {1e3*(t2-t1):.2f}",
                        g,
                        f.converged,
                        np.abs(l - (f.baseline_hat if p else f.mcf_hat)).max(),
                        np.max(np.abs(b - (f.params if p else 0))),
                    )

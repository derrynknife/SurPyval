"""Likelihood-ratio upper ends of a cumulative hazard, groups all entered late
and a covariate that is the same for all of a group (Exponential baselines)."""

import warnings
import numpy as np
import surpyval as sp


def data(seed, groups=8, size=4):
    r = np.random.default_rng(seed)
    g = np.repeat(np.arange(groups), size)
    n = groups * size
    Z = (g % 2).astype(float)
    u = r.gamma(2, 0.5, groups)[g]
    ta = 10 * (r.exponential(size=n) / (u * np.exp(0.5 * Z))) ** (1 / 1.5)
    tb = 14 * (r.exponential(size=n) / (u * np.exp(-0.3 * Z))) ** (1 / 1.2)
    t = np.minimum(ta, tb)
    e = np.where(ta < tb, "a", "b").astype(object)
    late = r.uniform(size=n) < 0.5
    late[::size] = True
    tl = np.where(late, t * r.uniform(0.2, 0.9, n), 0)
    c = t > 15
    t = np.where(c, np.maximum(15, tl * 1.1), t)
    e[c] = None
    return dict(x=t, e=e, Z=Z[:, None], groups=g, tl=tl)


if __name__ == "__main__":
    print("version", sp.__version__ if hasattr(sp, "__version__") else "")
    for seed in range(12):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = sp.CompetingRisksFrailty.fit(
                **data(seed),
                entry_selects="groups",
                distribution=sp.Exponential,
            )
        for alpha in (0.05, 0.01):
            for z in (0, 1):
                with warnings.catch_warnings(record=True) as told:
                    warnings.simplefilter("always")
                    ends = m.cb(
                        [5.0], [[z]], on="Hf", method="lr", alpha_ci=alpha
                    )
                print(
                    seed,
                    alpha,
                    z,
                    np.ravel(ends),
                    [str(w.message)[:80] for w in told],
                    flush=True,
                )

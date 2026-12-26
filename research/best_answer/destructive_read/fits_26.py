import numpy as np, warnings, pickle, sys, time
import surpyval as sp

warnings.simplefilter("ignore")
rng = np.random.default_rng(55)
R = []
for k in range(600):
    fam = ["Weibull", "LogLogistic"][k % 2]
    K = int(rng.integers(2, 6))
    times = np.sort(rng.choice(np.arange(1, 12), K, replace=False)) * 1.0
    x = np.repeat(times, rng.integers(1, 4, K))
    how = ["linear", "log", "sqrt"][rng.integers(3)]
    mu = np.interp(
        x, [x.min(), x.max()], rng.permutation([10, rng.uniform(0.5, 9)])
    )
    b = rng.choice([1.5, 4.0, 15.0])
    w = (
        np.log(rng.exponential(size=len(x)))
        if fam == "Weibull"
        else rng.logistic(size=len(x))
    )
    y = np.maximum(np.round(mu * np.exp(w / b), 1), 0.1)
    if k % 10 == 0:  # on a path
        y = np.round(mu, 3)
    c = rng.choice([0, 0, 0, 1, -1], len(x))
    q = rng.integers(0, 5)
    if q in (1, 3):
        c[x == times[-1]] = -1
    if q in (2, 3):
        c[x == times[0]] = -1
    if k % 7 == 0:
        c[(x != times[K // 2]) & (c == 0)] = rng.choice([1, -1])
    if not (c == 0).any():
        continue
    D = sp.DestructiveDegradation
    try:
        m = D.fit(x, y, 1.0, c=c, distribution=getattr(sp, fam), transform=how)
        v = (
            "fit",
            m.maximum,
            getattr(m, "maximum_exists", "-"),
            np.asarray(m.params, float),
        )
    except Exception as e:
        v = (type(e).__name__, str(e)[:300])
    R.append((k, fam, how, x, y, c, v))
pickle.dump(R, open(sys.argv[1], "wb"))

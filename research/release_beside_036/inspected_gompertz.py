import sys, json, warnings, numpy as np, surpyval as sp

warnings.simplefilter("ignore")
for s in range(int(sys.argv[1]), int(sys.argv[2])):
    r = np.random.default_rng([5, s])
    n = int(r.choice([10, 30, 150, 400]))
    T = [
        r.weibull(r.choice([0.7, 1.5, 4]), n) * 10,
        r.exponential(5, n),
        r.lognormal(1, 1, n),
    ][r.integers(3)]
    insp = np.round(
        (
            r.choice([r.uniform(0.05, 20, n), r.uniform(0.5, 1.5, n) * 8])
            if False
            else (
                r.uniform(0.05, 20, n)
                if r.random() < 0.5
                else r.choice([1.0, 3, 6, 12], n)
            )
        ),
        2,
    )
    c = np.where(T <= insp, -1, 1)
    x = insp.copy()
    k = {}
    if r.random() < 0.3:
        m = r.random(n) < 0.2
        x = np.where(m, np.round(T, 2) + 0.01, x)
        c = np.where(m, 0, c)
    if r.random() < 0.25:
        k["n"] = r.integers(1, 5, n)
    o = r.integers(4)
    if o == 1:
        k["lfp"] = True
    if o == 2:
        k["zi"] = True
        x = np.append(x, 0.0)
        c = np.append(c, 0)
        k["n"] = (
            np.append(k["n"], 2) if "n" in k else np.append(np.ones(n, int), 2)
        )
    try:
        m = sp.Gompertz.fit(x, c=c, **k)
        a = [m.maximum, -float(m.neg_ll()), list(map(float, m.params))]
    except Exception as e:
        a = [type(e).__name__, None, str(e)[:90]]
    print(json.dumps([s, n, sorted(k), a]), flush=True)

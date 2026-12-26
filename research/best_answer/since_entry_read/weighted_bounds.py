import numpy as np, warnings, surpyval as sp

rng = np.random.default_rng(13)
warnings.simplefilter("ignore")
n = 25
for kind, top in (
    ("Gumbel", [11.5, 12, 12.5]),
    ("Gumbel", [13.0, 14, 14.5]),
    ("Gompertz", [12, 12.5, 13]),
    ("GumbelPH", [11.5, 12, 12.5]),
    ("GumbelPO", [12.0, 13, 13]),
    ("PH:Gompertz", [12.0, 13, 12.5]),
):
    gz = "Gomp" in kind
    g = 5 + 0.5 * np.log(rng.exponential(size=n))
    u = np.array(top, float)
    e = 5 + 0.5 * u
    xs = e + 0.5 * np.exp(-u) * np.array([0.4, 2.5, 1.2])
    x = np.r_[g, xs]
    tl = np.r_[np.full(n, 0.0 if gz else -np.inf), e]
    w = np.r_[rng.uniform(0.5, 2, n), 1.0, 1.5, 0.7]
    Z = rng.normal(size=(n + 3, 1)).round(1)
    a, _, b = kind.partition(":")
    f = getattr(sp, a)(getattr(sp, b)) if b else getattr(sp, a)
    kw = {} if kind in ("Gumbel", "Gompertz") else {"Z": Z}
    m = f.fit(np.abs(x) if gz else x, tl=tl, w=w, **kw)
    print(
        kind,
        top,
        np.round(m.params, 5),
        round(m.neg_ll(), 6),
        [
            np.round(m.param_cb(p), 5).tolist()
            for p in (
                m.parameter_names
                if hasattr(m, "parameter_names")
                else m.dist.param_names
            )
        ],
    )

"""The random calls of the comparison with a release, by a seed alone: numpy
only, so that both versions are asked the same. ``one(seed)`` is a fit of one
sample and ``reg(seed)`` one of a regression: ``(name, kind, call)``, the call
in plain numbers."""

import numpy as np

INF = np.inf
AGES = "Weibull LogNormal LogLogistic Gamma Exponential Rayleigh Gompertz ExpoWeibull InverseGaussian BirnbaumSaunders GeneralizedGamma GeneralizedF".split()
REAL = "Normal Logistic Gumbel GumbelLEV".split()
UNIT = "Beta Beta4 Uniform".split()
COUNTS = "DiscreteWeibull Geometric Poisson NegativeBinomial BetaGeometric Binomial Bernoulli".split()


def plain(v):
    if isinstance(v, np.ndarray):
        return v.tolist()
    if isinstance(v, np.generic):
        return v.item()
    if isinstance(v, dict):
        return {k: plain(u) for k, u in v.items()}
    return v


def _ages(r, n):
    k = int(r.integers(4))
    x = [
        10 * r.weibull(r.choice([0.6, 1.0, 1.6, 4.0]), n),
        np.exp(r.normal(1.5, r.choice([0.1, 0.5, 1.2]), n)),
        r.exponential(5.0, n),
        r.uniform(0.5, 12.0, n),
    ][k]
    x = np.round(x + 0.05, int(r.choice([0, 1, 2, 2]))) + 0.1
    if r.random() < 0.2:
        x[: n // 2 + 1] = x[0]
    return x


def _rows(r, x, floor):
    """Censoring codes, and the two ends of each row."""
    n = x.size
    mix = [
        (1, 0, 0, 0),
        (0.6, 0.4, 0, 0),
        (0.5, 0.25, 0.25, 0),
        (0.4, 0.2, 0.1, 0.3),
        (0, 0.4, 0.3, 0.3),
        (0.05, 0.95, 0, 0),
        (0, 0.5, 0.5, 0),
    ]
    c = r.choice(
        [0, 1, -1, 2],
        n,
        p=mix[int(r.choice(7, p=[0.22, 0.28, 0.14, 0.14, 0.08, 0.07, 0.07]))],
    )
    a, b = x.copy(), x.copy()
    q = c == 2
    a[q] = np.maximum(np.round(x[q] - r.uniform(0.05, 3, q.sum()), 2), floor)
    b[q] = np.round(x[q] + r.uniform(0.05, 3, q.sum()), 2)
    return c, a, b


def _window(r, a, b, c, floor):
    n, out = a.size, {}
    kind = int(r.choice(7, p=[0.38, 0.12, 0.12, 0.1, 0.1, 0.08, 0.1]))
    if kind == 1:
        out["tl"] = float(
            np.round(max(a.min() - 0.3 * abs(a.min()) - 0.05, floor), 2)
        )
    if kind in (2, 4, 6):
        own = np.round(
            a - r.uniform(0.02, 0.9, n) * np.maximum(np.abs(a), 0.1), 2
        )
        own = np.where(own < a, own, a - 0.01)
        own = np.maximum(own, floor)
        out["tl"] = np.where(
            r.random(n) < r.choice([0.5, 1.0]),
            own,
            -INF if floor == -INF else floor,
        )
    if kind in (3, 4):
        end = (
            np.round(
                b + r.uniform(0.02, 1.5, n) * np.maximum(np.abs(b), 0.1), 2
            )
            + 0.01
        )
        out["tr"] = np.where(r.random(n) < r.choice([0.5, 1.0]), end, INF)
    if kind in (5, 6) and r.random() < 0.8:
        out["tr"] = float(
            np.round(
                b.max()
                + r.choice([0.02, 0.3, 2.0]) * max(abs(b.max()), 0.1)
                + 0.01,
                2,
            )
        )
    return out


def _weights(r, n):
    k = int(r.choice(5, p=[0.55, 0.2, 0.05, 0.15, 0.05]))
    return [
        {},
        {"n": r.integers(1, 6, n)},
        {"n": r.choice([1, 1000], n)},
        {"w": np.round(r.uniform(0.2, 2, n), 2)},
        {"n": r.integers(1, 4, n), "w": np.round(r.uniform(0.5, 1.5, n), 2)},
    ][k]


def _size(r):
    return int(
        r.choice(
            [2, 3, 4, 5, 7, 10, 16, 40, 120],
            p=[0.06, 0.1, 0.12, 0.14, 0.14, 0.14, 0.12, 0.12, 0.06],
        )
    )


def one(seed):
    r = np.random.default_rng([36, 1, seed])
    pool = [AGES, REAL, UNIT, COUNTS][
        int(r.choice(4, p=[0.62, 0.18, 0.06, 0.14]))
    ]
    name, n = str(r.choice(pool)), _size(r)
    x = _ages(r, n)
    floor = 0.0
    if pool is REAL:
        x, floor = np.round(x - 5, 2), -INF
    if pool is UNIT:
        x = np.clip(np.round(x / (x.max() + 1), 3), 0.01, 0.99)
    if pool is COUNTS:
        x = np.maximum(np.round(x), 1.0)
        if name == "Bernoulli":
            x = (x > np.median(x)).astype(float)
    c, a, b = _rows(r, x, floor)
    if pool is UNIT:
        b = np.minimum(b, 0.995)
        a = np.minimum(a, b)
    if pool is COUNTS:
        c = np.where(c == 2, 0, c)
        a, b = x.copy(), x.copy()
    k = {"c": c}
    k["x"] = np.c_[a, b] if (c == 2).any() else x
    k.update(_window(r, a, b, c, floor))
    if pool is UNIT and "tr" in k:
        k["tr"] = (
            np.minimum(k["tr"], 1.0) if np.ndim(k["tr"]) else min(k["tr"], 1.0)
        )
    if pool is COUNTS:
        for e in ("tl", "tr"):
            if e in k:
                k[e] = np.floor(k[e]) if e == "tl" else np.ceil(k[e])
    k.update(_weights(r, n))
    how = str(
        r.choice(
            ["MLE", "MPS", "MSE", "MPP", "MOM"],
            p=[0.68, 0.11, 0.07, 0.07, 0.07],
        )
    )
    if how != "MLE":
        k["how"] = how
        # what these take at all: one window, no weights of their own
        if r.random() < 0.8:
            k.pop("w", None)
            if how == "MOM":
                k = {"x": x, "how": how, **({"n": k["n"]} if "n" in k else {})}
            if how == "MPS":
                k["c"], k["x"] = np.where(c == 2, 0, c), x
                for e in ("tl", "tr"):
                    if e in k and np.ndim(k[e]):
                        k[e] = float(
                            (x.min() - 0.05) if e == "tl" else (x.max() + 1.0)
                        )
                        k[e] = (
                            max(k[e], floor)
                            if e == "tl"
                            else (1.0 if pool is UNIT else k[e])
                        )
    option = str(
        r.choice(
            ["", "offset", "zi", "lfp", "zi lfp", "fixed", "init"],
            p=[0.6, 0.12, 0.07, 0.11, 0.02, 0.05, 0.03],
        )
    )
    if "offset" in option or "lfp" in option:
        k[option.split()[-1]] = True
    if "zi" in option and pool is not REAL:
        k["zi"] = True
        if np.ndim(k["x"]) == 1:
            m = int(r.integers(1, 4))
            for e in list(k):
                if np.ndim(k[e]) and e != "x":
                    k[e] = np.r_[
                        {
                            "tl": np.zeros(m) - (0 if floor == 0 else INF),
                            "tr": np.full(m, INF),
                        }.get(e, np.zeros(m) if e == "c" else np.ones(m)),
                        k[e],
                    ]
            k["x"] = np.r_[np.zeros(m), k["x"]]
            k["c"] = (
                np.asarray(k["c"]).astype(int)
                if "c" in k
                else np.zeros(n + m, int)
            )
    if option in ("fixed", "init"):
        k[option] = float(r.choice([0.5, 1.0, 2.0, 6.0]))
    unit = (
        float(r.choice([1.0, 1.0, 1.0, 1.0, 1e-6, 1e6]))
        if pool in (AGES, REAL)
        else 1.0
    )
    if unit != 1:
        for e in ("x", "tl", "tr"):
            if e in k:
                k[e] = (
                    np.asarray(k[e]) * unit if np.ndim(k[e]) else k[e] * unit
                )
    if how == "MPP":
        # (0.36's default; it has changed since, so it is passed)
        k["heuristic"] = "Nelson-Aalen"
    return name, " ".join(q for q in (how, option) if q), plain(k)


BASE = "Weibull Weibull Weibull LogNormal Exponential Gamma Normal Gumbel Logistic LogLogistic Gompertz".split()
LIFE = "InversePower Arrhenius Linear Exponential Eyring".split()


def reg(seed):
    r = np.random.default_rng([36, 2, seed])
    kinds = "PH AFT PO AH Distributional AcceleratedLife Frailty CoxPH CoxFrailty MixtureCure PromotionTimeCure ZeroInflated ProportionalOdds IntervalCoxPH AdditiveHazards CoxMixedEffects RoystonParmarPH".split()
    p = np.array([18, 18, 9, 7, 9, 8, 6, 8, 2, 4, 3, 3, 1.5, 1.5, 1, 0.5, 0.5])
    kind, base = str(r.choice(kinds, p=p / p.sum())), str(r.choice(BASE))
    n = max(_size(r), 3)
    real = base in ("Normal", "Gumbel", "Logistic") and kind in (
        "PH",
        "AFT",
        "PO",
        "AH",
        "Distributional",
        "AcceleratedLife",
    )
    if kind in ("Frailty", "MixtureCure", "PromotionTimeCure", "ZeroInflated"):
        base = {
            "Normal": "Weibull",
            "Gumbel": "LogNormal",
            "Logistic": "Exponential",
            "Gompertz": "Weibull",
        }.get(base, base)
    if kind == "Frailty" and base == "LogLogistic":
        base = "LogNormal"
    q = int(r.choice([1, 1, 1, 2, 3]))
    how = int(r.integers(4))
    Z = [
        r.integers(0, 2, (n, q)).astype(float),
        np.round(r.normal(size=(n, q)), 1),
        np.round(r.uniform(1, 5, (n, q)), 1),
        r.integers(0, 3, (n, q)).astype(float),
    ][how]
    x = _ages(r, n) * np.exp(np.clip(-0.4 * (Z[:, 0] - Z[:, 0].mean()), -2, 2))
    x = np.round(x, 2) + 0.05
    floor = 0.0
    if real:
        x, floor = np.round(x - 5, 2), -INF
    c, a, b = _rows(r, x, floor)
    k = {"c": c, "x": np.c_[a, b] if (c == 2).any() else x}
    w = _window(r, a, b, c, floor)
    m = _weights(r, n)
    if kind == "AcceleratedLife":
        base2 = str(r.choice(LIFE))
        Z = np.round(r.choice([1.0, 1.5, 2.0, 3.0], (n, 1)), 2)
        base = base + " " + base2
    if kind in ("Frailty", "CoxFrailty", "CoxMixedEffects"):
        k["groups"] = r.integers(0, max(2, n // 3), n)
        m.pop("w", None)
        w.pop("tr", None)
        if kind != "Frailty":
            k["x"], k["c"], w = x, np.where(c == 1, 1, 0), {}
    if kind in (
        "CoxPH",
        "ProportionalOdds",
        "IntervalCoxPH",
        "AdditiveHazards",
    ):
        if kind != "IntervalCoxPH":
            k["x"], k["c"] = x, np.where(c == 1, 1, 0)
        w.pop("tr", None) if r.random() < 0.8 or kind != "CoxPH" else None
        if kind == "AdditiveHazards":
            w = {}
        if kind != "CoxPH":
            m.pop("w", None)
    k.update(w)
    k.update(m)
    k["Z"] = Z
    if kind == "ZeroInflated" and np.ndim(k["x"]) == 1:
        k["x"] = np.where(r.random(n) < 0.3, 0.0, k["x"])
        k["c"] = np.where(k["x"] == 0, 0, k["c"])
        k.pop("tl", None)
    if kind in ("PH", "AFT", "PO", "AH", "Distributional", "CoxPH"):
        o = r.random()
        if o < 0.06 and kind not in ("CoxPH", "Distributional"):
            k["fixed"] = float(r.choice([0.5, 1.0, 2.0]))
        elif o < 0.12 and kind in ("PH", "AFT", "PO", "CoxPH"):
            k["penalizer"] = float(r.choice([0.01, 0.5]))
        elif o < 0.17:
            k["center"] = True
    unit = float(r.choice([1.0, 1.0, 1.0, 1.0, 1.0, 1e-6, 1e6]))
    if unit != 1:
        for e in ("x", "tl", "tr"):
            if e in k:
                k[e] = (
                    np.asarray(k[e]) * unit if np.ndim(k[e]) else k[e] * unit
                )
    return base, kind, plain(k)

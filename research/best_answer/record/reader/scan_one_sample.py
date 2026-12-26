"""Random small samples: what the model says against the row it is of."""

import sys

sys.path.insert(0, ".")
import warnings, collections, time, numpy as np, surpyval as sp
from surpyval.utils.no_maximum import fit_anyway, NoFiniteMaximumError
from surpyval.utils import maximum_check as mc

warnings.simplefilter("ignore")
np.seterr(all="ignore")
group = sys.argv[1]
T = float(sys.argv[2])
t0 = time.time()
cnt = collections.defaultdict(collections.Counter)
shown = collections.Counter()


def data(r, kind, pos=True):
    n = int(r.integers(3, 9))
    x = np.round(r.weibull(r.uniform(0.6, 3), n) * 10 + 0.1, 1)
    if r.random() < 0.3:
        x = np.round(x) + 1.0
    if kind == "complete":
        return dict(x=x)
    if kind == "rc":
        return dict(x=x, c=r.choice([0, 1], n))
    if kind == "any":
        c = r.choice([0, 1, -1, 2], n)
        return dict(
            x=(
                [
                    (
                        [a, a + np.round(r.uniform(0.5, 6), 1)]
                        if k == 2
                        else [a, a]
                    )
                    for a, k in zip(x, c)
                ]
                if (c == 2).any()
                else x
            ),
            c=c,
        )
    if kind == "sided":
        return dict(x=x, c=r.choice([1, -1], n))
    d = data(r, "rc" if "rc" in kind else "any")
    y = np.asarray(d["x"], float)
    lo = y if y.ndim == 1 else y[:, 0]
    d["tl"] = np.where(
        r.random(len(lo)) < 0.8,
        np.round(lo * r.uniform(0, 0.95, len(lo)), 1),
        0.0,
    )
    if "tr" in kind:
        hi = y if y.ndim == 1 else y[:, 1]
        d["tr"] = np.where(
            r.random(len(lo)) < 0.5,
            hi + np.round(r.uniform(0.1, 9, len(lo)), 1),
            np.inf,
        )
        del d["tl"]
    return d


W = "Weibull LogNormal LogLogistic Normal Logistic Gumbel GumbelLEV".split()
G = {
    "plain": [
        (f, k, {})
        for f in W
        + [
            "DiscreteWeibull",
            "Exponential",
            "Rayleigh",
            "BirnbaumSaunders",
            "Poisson",
            "Geometric",
        ]
        for k in ("any", "sided", "complete")
    ],
    "some": [
        ("InverseGaussian", "rc", {}),
        ("InverseGaussian", "any", {}),
        ("Gamma", "complete", {}),
        ("Gamma", "any", {}),
        ("Beta", "complete", {}),
        ("Gompertz", "rc", {}),
        ("Gompertz", "any", {}),
        ("NegativeBinomial", "any", {}),
        ("BetaGeometric", "any", {}),
        ("Hypoexponential", "rc", {}),
        ("GeneralizedGamma", "complete", {}),
    ],
    "trunc": [
        (f, k, {})
        for f in W + ["Exponential", "Rayleigh"]
        for k in ("any tl", "rc tl", "any tr")
    ]
    + [("Gompertz", "rc tl", {})],
    "opts": [
        (f, k, o)
        for f in W[:3]
        + ["Exponential", "Rayleigh", "Gamma", "Gompertz", "InverseGaussian"]
        for k in ("any", "rc")
        for o in ({"lfp": True}, {"zi": True})
    ]
    + [
        ("Weibull", "rc", {"fixed": {"beta": 2.0}}),
        ("Normal", "any", {"fixed": {"mu": 9.0}}),
        ("LogNormal", "any", {"fixed": {"sigma": 1.0}}),
        ("Exponential", "rc", {"offset": True}),
        ("Rayleigh", "rc", {"offset": True}),
        ("Gompertz", "rc", {"offset": True}),
        ("InverseGaussian", "complete", {"offset": True}),
        ("Weibull", "rc", {"offset": True}),
        ("LogNormal", "rc", {"offset": True}),
    ],
}[group]
s = 0
while time.time() - t0 < T:
    s += 1
    for f, k, o in G:
        r = np.random.default_rng([77, s, len(f), len(k)])
        d = data(r, k)
        fam = getattr(sp, f)
        if f in (
            "Poisson",
            "Geometric",
            "NegativeBinomial",
            "BetaGeometric",
            "DiscreteWeibull",
        ):
            d["x"] = np.ceil(np.asarray(d["x"], float))
            if np.asarray(d["x"]).ndim == 2:
                d["x"] = d["x"] + np.outer(np.asarray(d["c"]) == 2, [0, 1])
            d.pop("tl", None)
            d.pop("tr", None)
        if f == "Beta":
            d["x"] = np.asarray(d["x"]) / 60.0
        if o.get("zi"):
            x = np.asarray(d["x"], float)
            d["x"] = np.concatenate([x, np.zeros((2,) + x.shape[1:])])
            d["c"] = np.r_[d.get("c", np.zeros(len(x), int)), 0, 0]
        w = r.random() < 0.25
        if w:
            d["w"] = np.round(r.uniform(0.3, 3, len(d["x"])), 1)
        key = (f, k, str(o))
        refused = False
        try:
            m = fam.fit(**d, **o)
        except NoFiniteMaximumError:
            refused = True
            try:
                with fit_anyway():
                    m = fam.fit(**d, **o)
            except Exception:
                cnt[key]["refused"] += 1
                continue
        except Exception as e:
            cnt[key]["error " + type(e).__name__] += 1
            continue
        a = mc.asked(m).exists
        cnt[key][
            ("REF " if refused else "")
            + m.maximum
            + "/"
            + str(a)
            + ("/w" if w else "")
        ] += 1
        bad = (
            a is True and (m.maximum == "no finite maximum" or refused)
        ) or (a is False and m.maximum in ("verified", "not proven"))
        if bad and shown[key] < 2:
            shown[key] += 1
            print(
                "CONFLICT",
                key,
                refused,
                m.maximum,
                a,
                {q: np.asarray(v).tolist() for q, v in d.items()},
                m.params,
                flush=True,
            )
        try:
            c = sp.from_dict(m.to_dict())
            assert c.maximum_exists is m.maximum_exists
        except Exception as e:
            if shown[key, "s"] < 1:
                shown[key, "s"] += 1
                print(
                    "SAVE",
                    key,
                    type(e).__name__,
                    str(e)[:150],
                    m.maximum,
                    m.maximum_exists,
                )
print("rounds", s)
for k, v in cnt.items():
    print(k, dict(v))

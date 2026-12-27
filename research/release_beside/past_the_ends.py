"""The functions of every life distribution, intensity and copula with each
parameter at, and just past, the end of its range, where the steps of a
numerical derivative can go. Run on two versions and compare the two files.

    PYTHONPATH=<checkout> python past_the_ends.py OUT.json
"""

import sys, json, warnings, numpy as np, surpyval as sp

warnings.simplefilter("ignore")
np.seterr(all="ignore")
from surpyval import recurrent as rc, multivariate as mv

out = {}
X = np.array([0.3, 1.0, 2.5, 7.0])


def go(tag, o, names, params, bounds):
    for j, (b) in enumerate(bounds):
        if b is None or (b[0] is None and b[1] is None):
            continue
        for end, sg in ((b[0], -1), (b[1], 1)):
            if end is None:
                continue
            for d in (1e-12, 1e-6, 1e-3, 0.05):
                for s in (sg, -sg):
                    p = list(params)
                    p[j] = end + s * d
                    for f in names:
                        if not hasattr(o, f):
                            continue
                        try:
                            v = np.asarray(
                                getattr(o, f)(X, *p), float
                            ).tolist()
                        except Exception as e:
                            v = type(e).__name__
                        out[f"{tag}|{f}|{j}|{end}|{s*d}"] = v


D = {
    "Weibull": (3, 1.5),
    "Exponential": (0.3,),
    "Gamma": (1.5, 0.5),
    "LogNormal": (1, 0.8),
    "LogLogistic": (3, 1.5),
    "Normal": (3, 1.5),
    "Gumbel": (3, 1.5),
    "GumbelLEV": (3, 1.5),
    "Logistic": (3, 1.5),
    "Rayleigh": (3,),
    "Gompertz": (0.1, 0.3),
    "ExpoWeibull": (3, 1.5, 1.2),
    "GeneralizedGamma": None,
    "GeneralizedF": None,
    "BirnbaumSaunders": (1, 3),
    "InverseGaussian": (3, 2),
    "Beta4": None,
}
for n in sorted(set(D) | {"Hypoexponential"}):
    o = getattr(sp, n, None)
    if o is None or not hasattr(o, "bounds"):
        continue
    p = D.get(n) or [1.2] * len(o.bounds)
    if len(p) != len(o.bounds):
        continue
    go(
        n,
        o,
        ("sf", "ff", "df", "Hf", "hf", "log_sf", "log_ff", "log_df"),
        p,
        o.bounds,
    )
for n, p in dict(
    Duane=(0.5, 1.2),
    CrowAMSAA=(3, 1.2),
    CoxLewis=(0.1, 0.1),
    GoelOkumoto=(20, 0.1),
    MusaOkumoto=(2, 0.1),
    InflectionS=(20, 0.1, 0.5),
    YamadaDelayedS=(20, 0.1),
    RayleighDefects=(20, 3),
    HPP=(0.4,),
).items():
    o = getattr(rc, n)
    b = o.bounds
    go(n, o, ("cif", "iif", "log_iif", "inv_cif"), p, b)
for n in ("Clayton", "Gumbel", "Frank", "Joe", "AMH", "Gaussian"):
    o = getattr(mv, n)
    U = np.array([0.1, 0.4, 0.7])
    V = np.array([0.3, 0.35, 0.9])
    for t0 in (0, 1, -1):
        for d in (0, 1e-12, -1e-12, 1e-7, -1e-7, 1e-4, -1e-4, 0.05, -0.05):
            for f in (
                "cdf",
                "pdf",
                "log_pdf",
                "_cdf",
                "_logpdf",
                "_log_density",
                "_h1",
                "_log_c",
            ):
                if hasattr(o, f):
                    try:
                        v = np.asarray(
                            getattr(o, f)(U, V, t0 + d), float
                        ).tolist()
                    except Exception as e:
                        v = type(e).__name__
                    out[f"{n}|{f}|{t0}|{d}"] = v
json.dump(out, open(sys.argv[1], "w"))

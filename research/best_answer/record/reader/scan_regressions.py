"""Rows of regressions and counts that say 'yes': random small samples."""

import sys

sys.path.insert(0, ".")
import warnings, collections, time, numpy as np, surpyval as sp
from surpyval.utils.no_maximum import NoFiniteMaximumError
from surpyval import recurrent as rec

warnings.simplefilter("ignore")
np.seterr(all="ignore")
T = float(sys.argv[2])
t0 = time.time()
cnt = collections.defaultdict(collections.Counter)
ex = {}
AL = sp.AcceleratedLife
LM = sp.life_models


def base(r, kind, p=1, groups=False):
    n = int(r.integers(8, 16))
    Z = (
        r.normal(size=(n, p)).round(1)
        if not groups
        else r.integers(0, 2, (n, p)).astype(float)
    )
    x = np.round(r.weibull(1.5, n) * 10 * np.exp(0.3 * Z[:, 0]) + 0.2, 1)
    d = dict(x=x, Z=Z)
    if kind == "complete":
        return d
    c = (
        r.choice([0, 0, 1], n)
        if kind.startswith("rc")
        else r.choice([0, 0, 1, -1, 2], n)
    )
    if (c == 2).any():
        d["x"] = [[a, a + 1.5] if k == 2 else [a, a] for a, k in zip(x, c)]
    d["c"] = c
    if "tl" in kind:
        d["tl"] = np.where(
            r.random(n) < 0.6, np.round(x * r.uniform(0, 0.9, n), 1), 0.0
        )
    if r.random() < 0.2:
        d["w"] = np.round(r.uniform(0.3, 3, n), 1)
    return d


def st(r, kind):
    d = base(r, kind)
    n = len(d["x"])
    d["Z"] = r.choice([1.0, 2.0, 3.0], n)
    return d


def cens(d):
    return d


def ev(r):
    n = int(r.integers(4, 14))
    return dict(x=np.sort(np.round(r.uniform(0.5, 60, n), 1)))


def evi(r):
    n = int(r.integers(6, 16))
    i = np.sort(r.integers(1, 5, n))
    x = np.round(r.uniform(0.5, 60, n), 1)
    o = np.lexsort((x, i))
    x, i = x[o], i[o]
    c = np.zeros(n, int)
    c[np.r_[i[1:] != i[:-1], True]] = 1
    return dict(x=x, i=i, c=c)


R = {}
for f in (
    "WeibullPH",
    "WeibullAFT",
    "ExponentialPH",
    "ExponentialAFT",
    "GumbelPH",
):
    for k in ("any", "rc tl"):
        R[f, k] = lambda r, f=f, k=k: getattr(sp, f).fit(**base(r, k))
R["PH(Geometric)", "rc"] = lambda r: (
    lambda d: sp.PH(sp.Geometric).fit(**{**d, "x": np.ceil(d["x"])})
)(base(r, "rc"))
R["PH(DiscreteWeibull)", "rc"] = lambda r: (
    lambda d: sp.PH(sp.DiscreteWeibull).fit(**{**d, "x": np.ceil(d["x"])})
)(base(r, "rc"))
for f in ("LogNormalAFT", "LogisticPO"):
    R[f, "any"] = lambda r, f=f: getattr(sp, f).fit(**base(r, "any"))
R["AFT(LogLogistic)", "any"] = lambda r: sp.AFT(sp.LogLogistic).fit(
    **base(r, "any")
)
for dn, ln, k in (
    ("Weibull", "Power", "any"),
    ("Weibull", "Eyring", "rc tl"),
    ("Exponential", "InversePower", "any"),
    ("Gumbel", "Linear", "any"),
    ("LogNormal", "Power", "any"),
    ("Normal", "Linear", "any"),
    ("Logistic", "Linear", "any"),
):
    R[f"AL {dn} {ln}", k] = lambda r, dn=dn, ln=ln, k=k: AL(
        getattr(sp, dn), getattr(LM, ln)
    ).fit(**st(r, k))
R["GammaAFT", "complete"] = lambda r: sp.GammaAFT.fit(**base(r, "complete"))
R["BinomialRegression", ""] = lambda r: sp.BinomialRegression.fit(
    r.integers(0, 3, 9), [2] * 9, Z=r.normal(size=(9, 1)).round(1)
)
R["DiscreteTimeRegression", "rc"] = lambda r: (
    lambda d: sp.DiscreteTimeRegression.fit(
        np.ceil(d["x"] / 5), Z=d["Z"], c=d["c"]
    )
)(base(r, "rc"))
for ti in ("breslow", "efron", "exact"):
    R["CoxPH " + ti, "rc tl"] = lambda r, ti=ti: (
        lambda d: sp.CoxPH.fit(**{**d, "x": np.ceil(d["x"])}, tie_method=ti)
    )(base(r, "rc tl", 2))
R["CoxPH penalty", "rc"] = lambda r: sp.CoxPH.fit(
    **base(r, "rc", 2), penalty=0.5
)
R["WeibullPH penalty", "rc"] = lambda r: sp.WeibullPH.fit(
    **base(r, "rc", 2), penalty=0.5
)
R["WeibullAH", "rc"] = lambda r: sp.WeibullAH.fit(**base(r, "rc"))
for f in ("CrowAMSAA", "Duane", "CoxLewis", "HPP"):
    R[f, "one"] = lambda r, f=f: getattr(rec, f).fit(**ev(r))
    R[f, "many"] = lambda r, f=f: getattr(rec, f).fit(**evi(r))
R["SplineNHPP", "many"] = lambda r: rec.SplineNHPP.fit(**evi(r))
R["JelinskiMoranda", ""] = lambda r: rec.JelinskiMoranda.fit(**ev(r))
R["PI NHPP", "many"] = lambda r: (
    lambda d: rec.ProportionalIntensityNHPP.fit(
        **d, Z=(d["i"] % 2)[:, None].astype(float)
    )
)(evi(r))
R["PI HPP", "many"] = lambda r: (
    lambda d: rec.ProportionalIntensityHPP.fit(
        **d, Z=(d["i"] % 2)[:, None].astype(float)
    )
)(evi(r))
R["AndersenGill", "many"] = lambda r: (
    lambda d: rec.AndersenGill.fit(**d, Z=(d["i"] % 2)[:, None].astype(float))
)(evi(r))
keys = list(R)
part = int(sys.argv[1])
keys = keys[part::3]
s = 0
while time.time() - t0 < T:
    s += 1
    for k in keys:
        r = np.random.default_rng([91, s])
        try:
            m = R[k](r)
        except NoFiniteMaximumError:
            cnt[k]["refused"] += 1
            continue
        except Exception as e:
            q = "error " + type(e).__name__ + " " + str(e)[:70]
            cnt[k][q] += 1
            continue
        try:
            E = m.maximum_exists
            C = m.maximum_check().status
        except Exception as e:
            E, C = "!!", type(e).__name__ + str(e)[:80]
        cnt[k][f"{m.maximum}/{E}/{C}"] += 1
        ex.setdefault((k, m.maximum), s)
        if s < 4:
            try:
                assert sp.from_dict(m.to_dict()).maximum_exists is E
            except Exception as e:
                cnt[k]["SAVE " + type(e).__name__ + str(e)[:60]] += 1
print("rounds", s)
[print(k, dict(v)) for k, v in cnt.items()]

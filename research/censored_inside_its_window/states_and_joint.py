from own import *
import surpyval.multistate as ms
from surpyval.utils.surpyval_data import SurpyvalData


# --- multi-state, two states: the univariate fit is the reference
def two(q, Z, e, how):
    x, c = np.asarray(q["x"], float), q["c"]
    N = len(c)
    to = np.where(c == 1, None, "B").astype(object)
    if x.ndim == 1:
        lo = np.where(c == -1, -inf, x)
        xx = np.column_stack([lo, x])
    else:
        xx = x
    k = dict(e=to, state=np.full(N, "A", object), i=np.arange(N))
    if "tl" in q:
        k["tl"] = np.where(np.isfinite(q["tl"]), q["tl"], 0.0)
    if "tr" in q:
        k["tr"] = q["tr"]
    if (c != -1).all() and (c != 2).all():
        xx = xx[:, 1]
    if how == "reg":
        return ms.ParametricMultiStateRegression.fit(xx, Z=Z, **k)
    if how == "bayes":
        return ms.ParametricMultiState.fit_bayes(xx, **k)
    if how == "regbayes":
        return ms.ParametricMultiStateRegression.fit_bayes(xx, Z=Z, **k)
    if how == "ph":
        return ms.MultiStateProportionalHazards.fit(xx, Z=Z, **k)
    if how == "dt":
        return ms.DiscreteTimeMultiState.fit(
            np.ceil(xx),
            Z=Z,
            **dict(k, tl=np.floor(k["tl"]) if "tl" in k else None),
        )
    if how == "np":
        return ms.MultiState.fit(xx, **k)
    return ms.ParametricMultiState.fit(xx, **k)


def get(m):
    o = numbers(m)
    if len(o) < 2:
        try:
            o["occ"] = np.ravel(m.occupancy(grid, "B"))
        except Exception as ex:
            o["occ"] = "?" + str(ex)[:60]
    return o


for h in ("par", "reg", "bayes", "regbayes", "ph", "dt", "np"):
    add(
        "ms",
        "multistate " + h,
        lambda q, Z, e, h=h: two(q, Z, e, h),
        extract=get,
    )


def ref(q, Z, e):
    d = dict(q)
    return sp.Weibull.fit(**d)


add("ms", "Weibull.fit (reference)", ref)


# --- joint
def joint(F):
    def f(q, Z, e):
        x = np.asarray(q["x"], float)
        c = q["c"]
        first = (
            np.where(c == -1, q.get("tl", np.zeros(len(c))), x)
            if x.ndim == 1
            else x[:, 0]
        )
        r = np.random.default_rng(3)
        mk = [
            {
                float(a): float(1 + 0.2 * a + r.normal() * 0.1)
                for a in np.round(np.array([0.3, 0.6, 0.9]) * first[j], 3)
            }
            for j in range(len(first))
        ]
        f.mk = mk
        return F.fit(markers=mk, **q)

    return f


def jdata(kind):
    pass


add("joint2", "WeibullJointPH", joint(sp.WeibullJointPH))
add("joint2", "WeibullJointAFT", joint(sp.WeibullJointAFT))


# --- the Bayesian fits
def pr(names):
    d = {}
    for n in names:
        d[n] = None
    return d


def bayes(F, reg):
    def f(q, Z, e):
        k = dict(q)
        if reg:
            k["Z"] = Z
        try:
            m = F.fit(**k)
        except Exception as ex:
            raise RuntimeError("fit: " + str(ex)[:200])
        try:
            return F.fit_bayes(**k)
        except ValueError as ex:
            if "prior" not in str(ex):
                raise
            names = [
                n for n in str(ex).split("do not determine")[-1].split(",")
            ]
            raise

    return f


def bnum(m):
    o = {}
    for a in ((grid,), (grid, np.zeros((1, 1))), (grid, np.zeros(1))):
        try:
            o["sf"] = np.ravel(np.asarray(m.sf(*a), float))
            break
        except Exception as ex:
            last = ex
    for f in ("log_evidence", "_log_z"):
        v = getattr(m, f, None)
        if isinstance(v, (float, int)):
            o[f] = float(v)
    if not o:
        raise RuntimeError("no numbers: " + str(last)[:100])
    return o


from surpyval.univariate.parametric.parametric_fitter import ParametricFitter
from surpyval.univariate.regression._regression_fitter import RegressionFitter

seen = set()
for n in sorted(dir(sp)):
    F = getattr(sp, n)
    if (
        id(F) in seen
        or not hasattr(F, "fit_bayes")
        or n.endswith("_")
        or n
        in (
            "CoxPH",
            "ParametricCompetingRisks",
            "ParametricCompetingRisksRegression",
        )
    ):
        continue
    if "recurrent" in type(F).__module__ or "recurrent" in getattr(
        F, "__module__", ""
    ):
        continue
    if isinstance(F, type):
        continue
    seen.add(id(F))
    add(
        "bayes",
        n,
        bayes(
            F,
            isinstance(F, RegressionFitter)
            or "istributional" in type(F).__module__
            or "RoystonParmarP" in n
            or "MixtureCure" in n,
        ),
        extract=bnum,
    )
if __name__ == "__main__":
    for g in sys.argv[1].split(","):
        for name, fit, k in G[g]:
            if len(sys.argv) > 3 and not name.startswith(
                tuple(sys.argv[3].split(","))
            ):
                continue
            compare(name, fit, **k)

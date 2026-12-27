import numpy as np, surpyval as sp, warnings

I = np.inf


def go(tag, f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m = f()
        except Exception as e:
            print(tag, type(e).__name__, str(e)[:300])
            return
    print(
        "##",
        tag,
        np.round(m.params, 3),
        round(float(m.neg_ll()), 5),
        m.maximum,
        "exists:",
        getattr(m, "maximum_exists", "-"),
    )
    for q in w:
        print("   ", str(q.message))
    return m


x = [9.4, 6.1, 10.7, 5.0, 1.6, 4.6, 3.7]
n = [3, 3, 2, 2, 1, 1, 3]
tl = [-I, 3, 6, 3, -I, 2, 2]
tr = [10, 7, 11, 6, 2, 5, 4]
Z = np.array([0.1, 0.9, 0.7, 0.6, -0.5, -0.1, 0.3])[:, None]
m = go("606 WeibullPH", lambda: sp.WeibullPH.fit(x, Z=Z, n=n, tl=tl, tr=tr))
sd = np.std(Z)
b = 2.437
b = np.exp(2.437)
a = np.exp(38.627 / b)
g = -16.935 / sd
print(
    "   the package at a peak of mine: alpha,beta,coef",
    a,
    b,
    g,
    "neg_ll",
    float(sp.WeibullPH.neg_ll(m.data, a, b, g)),
)
go(
    "606 with init there",
    lambda: sp.WeibullPH.fit(x, Z=Z, n=n, tl=tl, tr=tr, init=[a, b, g]),
)
x = [10.7, 4.8, 5.0, 2.4, 1.3, 4.9]
tr = [11, 6, 9, 4, 3, 5]
Z = np.array([0, 1, 0, 0, 1, 1.0])[:, None]
for k in ("WeibullPH", "WeibullAFT"):
    go(k + " plain", lambda: getattr(sp, k).fit(x, Z=Z, tr=tr))
    go(k + " center", lambda: getattr(sp, k).fit(x, Z=Z, tr=tr, center=True))
    go(
        k + " weights",
        lambda: getattr(sp, k).fit(x, Z=Z, tr=tr, w=[1, 2, 0.5, 1, 1, 1.5]),
    )
    go(
        k + " weights x1000",
        lambda: getattr(sp, k).fit(
            x, Z=Z, tr=tr, w=[1000, 2000, 500, 1000, 1000, 1500]
        ),
    )
    go(
        k + " units",
        lambda: getattr(sp, k).fit(
            np.array(x) * 1e6, Z=Z, tr=np.array(tr) * 1e6
        ),
    )
    go(k + " Z far", lambda: getattr(sp, k).fit(x, Z=Z + 5000, tr=tr))
x = [1.6, 2.1, 4.7, 3.5, 9.6, 1.2, 3.2]
n = [1, 2, 3, 1, 3, 1, 3]
tr = [2, 3, 5, 4, 10, 2, 4]
Z = np.array([1.5, 1.1, -0.1, 0.9, -0.6, 0.8, -0.5])[:, None]
go("AFT Normal, a peak", lambda: sp.AFT(sp.Normal).fit(x, Z=Z, n=n, tr=tr))

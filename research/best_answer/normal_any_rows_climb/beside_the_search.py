import numpy as np, surpyval as sp, sys, time, warnings
from collections import Counter
from unittest import mock
from surpyval.univariate.parametric.fitters import mle

inf = np.inf


def one(D, kw, new):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        t = time.time()
        try:
            if new:
                m = D.fit(**kw)
            else:
                with (
                    mock.patch.object(mle, "_up_a_peak", lambda m: None),
                    mock.patch.object(
                        mle, "_without_a_search", lambda m: None
                    ),
                ):
                    m = D.fit(**kw)
        except Exception as e:
            return (type(e).__name__ + str(e)[:60], None, [], time.time() - t)
        return (
            m.maximum,
            m,
            sorted(str(q.message)[:70] for q in w),
            time.time() - t,
        )


def data(s):
    rng = np.random.default_rng([s, 91])
    N = int(rng.integers(3, 40))
    LN = s % 2
    z = rng.normal(size=N) * 10 ** rng.uniform(-1.2, 0.2)
    unit = 10.0 ** rng.integers(-6, 7)
    x = np.exp(z) * 5 if LN else 5 + z
    mix = [
        (0.6, 0.4, 0, 0),
        (0.4, 0.3, 0.3, 0),
        (0.4, 0.2, 0.2, 0.2),
        (0, 0.4, 0.3, 0.3),
        (0, 0.5, 0.5, 0),
        (0.8, 0, 0.2, 0),
    ][rng.integers(6)]
    c = rng.choice([0, 1, -1, 2], N, p=mix)
    wd = np.abs(x) * rng.uniform(0.02, 0.6, N)
    X = np.where(c == 2, x + wd, x)
    k = rng.integers(5)
    pl, pr = [(1, 0), (0.6, 0), (0, 0.7), (0.5, 0.5), (1, 1)][k]
    lo = x - np.abs(x) * rng.uniform(0.02, 0.7, N)
    hi = X + np.abs(X) * rng.uniform(0.02, 1.5, N)
    if rng.random() < 0.35:
        a = x.min() - 0.05 * abs(x.min())
        b = X.max() + 0.05 * abs(X.max())
        lo[:] = a
        hi[:] = b
    if rng.random() < 0.1:
        lo[:] = 0 if LN else -1e300
    tl = np.where(rng.random(N) < pl, lo, -inf)
    tr = np.where(rng.random(N) < pr, hi, inf)
    xx = (
        [
            [a * unit, b * unit] if q == 2 else a * unit
            for a, b, q in zip(x, X, c)
        ]
        if (c == 2).any()
        else x * unit
    )
    if (c == 2).any():
        xx = np.array([[a * unit, b * unit] for a, b in zip(x, X)])
    kw = dict(x=xx, c=c, tl=tl * unit, tr=tr * unit)
    if rng.random() < 0.3:
        kw["n"] = rng.integers(1, 9, N)
    return [sp.Normal, sp.LogNormal][LN], kw, (tuple(mix), int(k), float(unit))


if __name__ == "__main__":
    C = Counter()
    T = [0, 0]
    for s in range(int(sys.argv[1]), int(sys.argv[2])):
        D, kw, what = data(s)
        A = one(D, kw, True)
        B = one(D, kw, False)
        T[0] += A[3]
        T[1] += B[3]
        same = A[2] == B[2]
        C[
            B[0][:40],
            A[0][:40],
            "same warnings" if same else "warnings differ",
        ] += 1
        if A[0] != B[0] or not same:
            print(
                "DIFF",
                s,
                what,
                B[0],
                "->",
                A[0],
                (
                    None
                    if A[1] is None or B[1] is None
                    else (B[1].neg_ll(), A[1].neg_ll())
                ),
            )
        if A[1] is not None and B[1] is not None:
            d = float(A[1].neg_ll() - B[1].neg_ll())
            size = max(1, abs(B[1].neg_ll()))
            if d > 1e-9 * size:
                print("LOWER", s, what, d, A[0], B[0])
            if d < -1e-7 * size:
                print("HIGHER", s, what, -d, B[0], A[0])
    for q in sorted(C.items(), key=lambda z: -z[1]):
        print(q)
    print("time new, dev", [round(v, 1) for v in T])

import numpy as np, surpyval as sp, warnings
from autograd import value_and_grad
from surpyval.bayes import LogLikelihood

X = np.array([4, 5, 5.5, 6, 7.0])
c = np.array([0, 0, 0, 1, 0])
I = np.inf


def go(t, f):
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        try:
            m = f()
            r = (
                np.round(m.params, 4).tolist(),
                round(float(getattr(m, "p", 1)), 4),
                round(float(m.neg_ll()), 5),
                m.maximum,
            )
        except Exception as e:
            r = f"{type(e).__name__} {str(e)[:120]}"
    print(t, r, [str(q.message)[:60] for q in w][:2])


print("-- fits")
go("Gumbel lfp alone", lambda: sp.Gumbel.fit(X, c=c, lfp=True))
for e in (24.0, 40.0):
    go(
        f"Gumbel lfp window {e}-{e+2}",
        lambda: sp.Gumbel.fit(
            np.r_[X, e + 0.5],
            c=np.r_[c, -1],
            tl=np.r_[np.full(5, -I), e],
            tr=np.r_[np.full(5, I), e + 2],
            lfp=True,
        ),
    )
go(
    "Gumbel lfp entry 24",
    lambda: sp.Gumbel.fit(
        np.r_[X, 24.5], c=np.r_[c, -1], tl=np.r_[np.full(5, -I), 24], lfp=True
    ),
)
Y = -X
cc = -c
go("GumbelLEV alone", lambda: sp.GumbelLEV.fit(Y, c=cc))
for e in (13.0, 24.0, 60.0):
    go(
        f"GumbelLEV closes {-e}",
        lambda: sp.GumbelLEV.fit(
            np.r_[Y, -e - 0.5], c=np.r_[cc, 1], tr=np.r_[np.full(5, I), -e]
        ),
    )
z = np.array([[0.1], [0.5], [-0.3], [0.2], [0], [0]])
go(
    "AFT LEV",
    lambda: sp.AFT(sp.GumbelLEV).fit(
        np.r_[Y, -24.5], Z=z, c=np.r_[cc, 1], tr=np.r_[np.full(5, I), -24.0]
    ),
)
try:
    from surpyval.bayes._lean import LeanLikelihood

    print("-- sampler")
    d = sp.SurpyvalData(
        np.r_[X, 24.5],
        np.r_[c, -1],
        t=np.c_[np.r_[np.full(5, -I), 24], np.r_[np.full(5, I), 26]],
    )
    e = sp.SurpyvalData(X, c)
    from surpyval.bayes.likelihood import log_posterior_and_grad

    pri = {
        "mu": sp.Normal.from_params([5, 3]),
        "sigma": sp.Gamma.from_params([2, 2]),
        "lfp_p": sp.Beta.from_params([4, 2]),
    }
    for P in ([5.0, 0.6, 0.8], [5.0, 0.4, 0.8]):
        print(
            P,
            "alone",
            float(LogLikelihood(sp.Gumbel, e, lfp=True)(np.array(P))),
            "grid",
            float(LogLikelihood(sp.Gumbel, d, lfp=True)(np.array(P))),
            "sampler",
            float(LeanLikelihood(sp.Gumbel, d, lfp=True)(np.array(P))),
        )
except Exception as q:
    print(type(q), q)

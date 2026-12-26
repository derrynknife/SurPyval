import numpy as np, warnings, surpyval as sp
import surpyval.diagnostics as D

rng = np.random.default_rng(4)
n = 60
z = rng.integers(0, 3, n) * 1.0
for kind in (
    "GumbelPH",
    "GumbelAFT",
    "WeibullPH",
    "WeibullAFT",
    "PH:Gompertz",
    "AFT:Gompertz",
):
    for far in (12.0, 24.0, 40.0):
        x = (
            (5 + np.log(rng.exponential(size=n)) * 0.6)
            if "Gum" in kind
            else 5 * rng.weibull(6, n)
        )
        c = np.zeros(n, int)
        tl = np.zeros(n) if "Gum" not in kind else np.full(n, -np.inf)
        X = np.r_[x, far + 0.3]
        C = np.r_[c, 0 if far == 12 else -1]
        T = np.r_[tl, far]
        Z = np.r_[z, 1.0][:, None]
        a, _, b = kind.partition(":")
        f = getattr(sp, a)(getattr(sp, b)) if b else getattr(sp, a)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                m = f.fit(X, Z=Z, c=C, tl=T)
            except Exception as e:
                print(kind, far, "fit", str(e)[:100])
                continue
            for nm in [
                q
                for q in dir(m)
                if "check" in q or "assump" in q or "diagn" in q
            ] + [
                "F:" + q
                for q in dir(D)
                if "ph" in q.lower()
                or "aft" in q.lower()
                or "check" in q.lower()
            ]:
                try:
                    g = (
                        getattr(D, nm[2:])
                        if nm[:2] == "F:"
                        else getattr(m, nm)
                    )
                    r = g(m) if nm[:2] == "F:" else g()
                    print(kind, far, nm, "ok")
                except Exception as e:
                    print(kind, far, nm, type(e).__name__, str(e)[:110])

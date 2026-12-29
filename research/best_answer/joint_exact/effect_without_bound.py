"""The likelihood's limit as the effect of a fading exposure grows without bound: an
item fails when its exposure crosses a level, which is a closed formula."""

import warnings, numpy as np, surpyval as sp, sys
from scipy.optimize import minimize
from scipy.stats import norm, multivariate_normal as mvn, chi2
from surpyval.tests.conformance.registry_cases import joint_data

warnings.simplefilter("ignore")
d = dict(joint_data() if callable(joint_data) else joint_data)
x = np.asarray(d["x"], float)
cens = np.asarray(d["c"])
n = np.asarray(d.get("n", np.ones(x.size)))
Z = np.asarray(d["Z"], float).ravel()
print(
    {k: np.shape(v) if k != "markers" else len(v) for k, v in d.items()},
    set(cens),
    set(n),
)
M = d["markers"]
X = d.pop("x")
m = sp.JointPH(
    sp.Weibull, link="cumulative", weight=("exponential", 180.0)
).fit(X, **d)
m.param_cb("b", method="lr")
s = m.__dict__["_lr_newton"][1]
best = s.best
W = np.linalg.inv(s.W)
crit = chi2.ppf(0.95, 1) / 2
F = lambda w: s.F(W @ (w - s.w_hat))
S0 = 180.0
zc = Z - np.average(Z, weights=n)
print("zbar", np.average(Z, weights=n), m._zbar, "best", best)
E_ = np.exp(-x / S0)
C = np.stack([S0 * (1 - E_), S0 * (x - S0 * (1 - E_))], 1)
dC = np.stack([E_, S0 * (1 - E_)], 1)


def data(i):
    q = M[i]
    return np.array(list(q.keys()), float), np.array(list(q.values()), float)


R = [data(i) for i in range(x.size)]


def limit(u, parts=False):
    # u: a b ac bc L11 L22 L21 lsd | kappa rho gam
    a, b, ac, bc, l1, l2, l21, ls, k, lr, g = u
    rho = np.exp(lr)
    L = np.array([[l1, 0], [l21, l2]])
    D = L @ L.T
    s2 = np.exp(2 * ls)
    out = 0
    for i, (t, y) in enumerate(R):
        G = np.stack([np.ones(t.size), t], 1)
        mu = np.array([a + ac * zc[i], b + bc * zc[i]])
        V = G @ D @ G.T + s2 * np.eye(t.size)
        r = y - G @ mu
        Vi = np.linalg.inv(V)
        ll = -0.5 * (r @ Vi @ r + np.linalg.slogdet(2 * np.pi * V)[1])
        pm = mu + D @ G.T @ Vi @ r
        PV = D - D @ G.T @ Vi @ G @ D
        cm = C[i] @ pm
        cv = C[i] @ PV @ C[i]
        ki = k - rho * (np.log(x[i]) - s.age) - g * zc[i]
        if cens[i] == 1:
            ll += norm.logcdf((ki - cm) / np.sqrt(cv))
        else:
            b_ = pm + PV @ C[i] * (ki - cm) / cv
            sl = dC[i] @ b_ + rho / x[i]
            sv = max(
                dC[i] @ PV @ dC[i] - (dC[i] @ PV @ C[i]) ** 2 / cv, 1e-300
            )
            q = sl / np.sqrt(sv)
            up = sl * norm.cdf(q) + np.sqrt(sv) * norm.pdf(q)  # E[(slope)+]
            ll += norm.logpdf(ki, cm, np.sqrt(cv)) + np.log(max(up, 1e-300))
        out -= n[i] * ll
    return out - best


w = s.w_hat
mk = list(w[:8])
sc = np.array([0.1, 3e-4, 0.1, 3e-4, 0.1, 3e-4, 3e-4, 0.05, 50, 1, 30])
res = []
for k0 in (300, 420, 600):
    for lr0 in (-3, 1, 4):
        u0 = np.array(mk + [k0, lr0, 0.0])
        f = lambda v: (lambda q: q if np.isfinite(q) else 1e6)(
            limit(u0 + v * sc)
        )
        o = minimize(f, np.zeros(11), method="BFGS", options=dict(maxiter=400))
        o2 = minimize(
            f,
            o.x,
            method="Nelder-Mead",
            options=dict(maxiter=4000, xatol=1e-5, fatol=1e-7, adaptive=True),
        )
        o = minimize(f, o2.x, method="BFGS")
        res.append((o.fun, u0 + o.x * sc))
        print(
            k0,
            lr0,
            round(o.fun, 4),
            np.array2string(res[-1][1], precision=4, max_line_width=200),
            flush=True,
        )
res.sort(key=lambda r: r[0])
u = res[0][1]
print("LIMIT half deviance", res[0][0], "crit", crit)
for e in (0.1, 0.3, 1, 3):
    # the same place at a finite effect
    for k_ in (0,):
        rho = np.exp(u[9])
        beta = max(rho * e, 1e-6)
        lev = -e * u[8]
        val = []
        for sh in np.linspace(-12, 12, 49):
            w = np.r_[u[:8], lev + sh, beta, e * u[10], e]
            try:
                val.append((F(w), sh))
            except Exception as ex:
                val.append((np.inf, sh))
        print(
            "e", e, "F at that place, best level shift", min(val), flush=True
        )

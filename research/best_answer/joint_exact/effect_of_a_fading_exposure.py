"""The profile of the effect of a fading exposure, the effect held and all
else free, from four starts: does it cross where the bound by Newton is?"""

import warnings, time, numpy as np, surpyval as sp
from scipy.optimize import minimize
from scipy.stats import chi2
from scipy.linalg import null_space
from surpyval.tests.conformance.registry_cases import joint_data
from surpyval.univariate.joint import _newton

warnings.simplefilter("ignore")
d = dict(joint_data() if callable(joint_data) else joint_data)
x = d.pop("x")
m = sp.JointPH(
    sp.Weibull, link="cumulative", weight=("exponential", 180.0)
).fit(x, **d)
c = chi2.ppf(0.95, 1) / 2
hi = m.param_cb("cumulative_effect", method="lr")
print(hi, "crit", c)
s = m.__dict__["_lr_newton"][1]
names = list(m.parameter_names)
J = names.index("cumulative_effect")
I = [i for i in range(s.w_hat.size) if abs(s.w_hat[i] - m.params[J]) < 1e-9]
print("coord", I)
i = I[0]
r = s.W[i]
N = null_space(r[None])
Wi = np.linalg.inv(s.W)
sc = np.linalg.norm(s.W, axis=1)
jb = int(s.shape[0])
ja = int(s.scale[0])
own = [k for k in range(s.w_hat.size) if k != i]
print("beta coord", jb, s.w_hat[jb], "level", s.w_hat[ja], flush=True)


def prof(e, w0):
    def w_of(u):
        w = np.empty(s.w_hat.size)
        w[i] = e
        w[own] = u * sc[own]
        return w

    def fg(u):
        z = Wi @ (w_of(u) - s.w_hat)
        v = s.F(z)
        if not np.isfinite(v):
            return 1e4, np.zeros(u.size)
        # slope(z) is dF/dz = W' dF/dw
        return v, (np.linalg.solve(s.W.T, s.slope(z)))[own] * sc[own]

    lo = [(1e-3 / sc[k], None) if k == jb else (None, None) for k in own]
    o = minimize(
        fg,
        w0[own] / sc[own],
        jac=True,
        method="L-BFGS-B",
        bounds=lo,
        options=dict(maxiter=150, ftol=1e-11, gtol=1e-5, maxls=40),
    )
    return o.fun, w_of(o.x), o.message


best = s.w_hat.copy()
for e in [
    0.0079,
    0.009,
    0.0100,
    0.0105,
    0.0110,
    0.01106,
    0.01108,
    0.0112,
    0.0115,
    0.012,
    0.013,
    0.015,
    0.018,
    0.022,
    0.03,
]:
    out = []
    for beta in (None, 0.05, 0.4, 1.5):
        w0 = best.copy()
        if beta:
            w0[jb] = beta
        try:
            out.append(prof(e, w0))
        except Exception as ex:
            print(e, beta, repr(ex))
            continue
    out.sort(key=lambda q: q[0])
    best = out[0][1]
    print(
        e,
        "F",
        [round(o[0], 5) for o in out],
        "inside",
        out[0][0] <= c,
        "beta",
        round(best[jb], 4),
        "level",
        round(best[ja], 3),
        "w",
        np.round(best, 4),
        flush=True,
    )

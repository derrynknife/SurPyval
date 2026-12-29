"""The profile of the effect of a fading exposure at the values given, all else free,
from four starts: does it come back into the region further out?"""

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
import sys


def prof(e, w0):
    # u: w, but the level as level + log beta, and log beta; scaled
    def w_of(u):
        w = np.empty(s.w_hat.size)
        w[i] = e
        w[own] = u * sc2[own]
        w[jb] = np.exp(u[own.index(jb)])
        w[ja] -= np.log(w[jb])
        return w

    def fg(u):
        w = w_of(u)
        z = Wi @ (w - s.w_hat)
        v = s.F(z)
        if not np.isfinite(v):
            return 1e6, np.zeros(u.size)
        g = np.linalg.solve(s.W.T, s.slope(z))
        h = g * sc2
        h[jb] = g[jb] * w[jb] - g[ja]
        return v, h[own]

    u0 = w0.copy()
    u0[ja] += np.log(w0[jb])
    u0 = u0 / sc2
    u0[jb] = np.log(w0[jb])
    u0 = u0[own]
    b = [(-14, 2) if k == jb else (None, None) for k in own]
    o = minimize(
        fg,
        u0,
        jac=True,
        method="L-BFGS-B",
        bounds=b,
        options=dict(maxiter=120, ftol=1e-9, maxls=30),
    )
    return o.fun, w_of(o.x)


sc2 = sc.copy()
sc2[ja] = 0.3
# the place the limit has, and the fit's
far = np.array(
    [
        3.3106,
        2.1373e-3,
        1.1878e-1,
        -2.3527e-4,
        1.0693,
        5.5332e-4,
        7.4505e-4,
        -0.17991,
    ]
)


def from_far(e):
    w = np.empty(s.w_hat.size)
    w[:8] = far
    w[jb] = 1e-5
    w[10] = e * 65.987
    w[i] = e
    w[ja] = -e * 666.48 + np.log(e * 0.5 * 400) - np.log(1e-5)
    return w


prev = s.w_hat.copy()
for e in map(float, sys.argv[1:]):
    f = e / prev[i]
    a = prev.copy()
    a[:4] /= f
    b = prev.copy()
    b[ja] *= f
    b[10] *= f
    out = []
    for name, w0 in (
        ("before", prev),
        ("lower marker", a),
        ("lower level", b),
        ("the limit's", from_far(e)),
    ):
        t0 = time.time()
        try:
            v, w = prof(e, w0.copy())
            out.append((v, name, w))
        except Exception as ex:
            print("  ", e, name, repr(ex)[:80])
    out.sort(key=lambda q: q[0])
    prev = out[0][2]
    print(
        e,
        [(o[1], round(o[0], 3)) for o in out],
        "beta %.2g" % prev[jb],
        "w",
        np.array2string(prev, precision=4, max_line_width=250),
        flush=True,
    )

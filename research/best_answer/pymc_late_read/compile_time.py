import sys, time, resource, numpy as np, warnings

warnings.simplefilter("ignore")
t0 = time.time()
import pytensor, pytensor.tensor as pt, surpyval as sp
from surpyval.pymc import log_likelihood, mixture_log_likelihood

name, tag = sys.argv[1:3]
d = getattr(sp, name.split("-")[0])
kw = {
    "none": dict(x=[3, 5, 4, 6], c=[0, 1, 0, -1]),
    "late": dict(x=[3, 5, 4, 6], c=[0, 1, 0, -1], tl=[0, 1, 2, 0]),
    "both": dict(
        x=[3, 5, 4, 6],
        c=[0, 1, 0, -1],
        tl=[0, 1, 2, 0],
        tr=[np.inf, 9, np.inf, 8],
    ),
}[tag]
at = {
    "GeneralizedGamma": (1.4, 0.3, 0.5),
    "Gamma": (4.0, 1.0),
    "Gompertz": (0.5, 0.02),
}.get(name.split("-")[0], (4.0, 2.0))
if name.endswith("-mix"):
    v = [pt.dvector(q) for q in d.parameter_names]
    at = [np.array([a, a * 1.2]) for a in at]
    f0 = lambda: mixture_log_likelihood(
        d,
        **kw,
        weights=np.array([0.4, 0.6]),
        **dict(zip(d.parameter_names, v)),
    )
else:
    v = [pt.dscalar(q) for q in d.parameter_names]
    f0 = lambda: log_likelihood(d, **kw, **dict(zip(d.parameter_names, v)))
s = time.time()
t = f0()
f = pytensor.function(v, [t, *pytensor.grad(t, v)])
a = time.time() - s
s = time.time()
r = f(*at)
b = time.time() - s
s = time.time()
k = 2000 if b < 60 else 50
for _ in range(k):
    f(*at)
print(
    sys.argv[3],
    name,
    tag,
    "compile",
    round(a, 1),
    "first call",
    round(b, 1),
    "then ms",
    round((time.time() - s) / k * 1e3, 3),
    "MB",
    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024,
    float(r[0]),
    flush=True,
)

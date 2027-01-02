"""Four bounds of the model with a fading exposure, by Newton and by the
region search."""

import sys, warnings, time, numpy as np, surpyval as sp
from surpyval.tests.conformance.registry_cases import joint_data
from surpyval.univariate.joint import _bounds

warnings.simplefilter("ignore")
d = dict(joint_data() if callable(joint_data) else joint_data)
x = d.pop("x")
m = sp.JointPH(
    sp.Weibull, link="cumulative", weight=("exponential", 180.0)
).fit(x, **d)
for n in sys.argv[1:]:
    t = time.time()
    a = m.param_cb(n, method="lr")
    ta = time.time() - t
    k = _bounds._by_newton
    _bounds._by_newton = lambda *a, **k: None
    t = time.time()
    b = m.param_cb(n, method="lr")
    tb = time.time() - t
    _bounds._by_newton = k
    print(
        n,
        a,
        b,
        "rel apart",
        np.max(np.abs(a / b - 1)),
        "s",
        round(ta, 1),
        round(tb, 1),
        flush=True,
    )

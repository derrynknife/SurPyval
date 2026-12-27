import numpy as np, surpyval as sp
from autograd import grad

for Q in (0.0, 0.05):
    for f in ("log_sf", "log_ff"):
        g = grad(
            lambda m: getattr(sp.GeneralizedGamma, f)(
                np.array([1.0]), m, 0.5, Q
            )[0]
        )
        print(
            "package",
            Q,
            f,
            [round(float(g(m)), 5) for m in (-1e-6, 0.0, 1e-6)],
        )
try:
    import pytensor, pytensor.tensor as pt
    from surpyval.pymc import log_likelihood

    m = pt.dscalar()
    t = log_likelihood(
        sp.GeneralizedGamma, x=[1.0], c=[1], mu=m, sigma=0.5, Q=0.05
    )
    h = pytensor.function([m], pytensor.grad(t, m))
    print("pymc .05", [float(h(v)) for v in (-1e-6, 0.0, 1e-6)])
except ImportError:
    pass

import sys

sys.argv = ["x", "none", "300"]
from states_and_joint import *

# no marker effect can be judged by hand: the likelihoods of the two forms at the same parameters
from surpyval.univariate.joint import _likelihood as L

for F in ("WeibullJointPH", "WeibullJointAFT"):
    a, b, Z, e = data("S", 0, 20)
    g = joint(getattr(sp, F))
    m = [None, None]
    for j, q in enumerate((b, a)):
        try:
            m[j] = g(q, Z, e)
            print(
                F,
                "c=2" if j == 0 else "c=1, tr",
                float(m[j].neg_ll()),
                np.round(np.ravel(m[j].params).astype(float), 4).tolist(),
                m[j].maximum,
                flush=True,
            )
        except Exception as ex:
            print(F, j, short(ex), flush=True)

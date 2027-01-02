"""The two count rules of the joint fits left out: what the fits say then.
It runs a copy of ``joint_ph.py`` with the two refusals taken out."""

import warnings
import numpy as np

warnings.simplefilter("ignore")
import surpyval as sp
from surpyval.univariate.joint import joint_ph as j

src = open(j.__file__).read()
# bypass the two count rules
import types

s2 = src.replace("    if fitted < q + 2:\n", "    if False:\n", 1)
assert s2 != src
s3 = s2.replace("    if short:\n", "    if False:\n", 1)
assert s3 != s2
exec(compile(s3, j.__file__, "exec"), j.__dict__)
rng = np.random.default_rng(4)


def data(n, read, fail, modes=False):
    a, b = rng.normal(1, 0.3, n), rng.normal(0.5, 0.1, n)
    x = np.round(rng.uniform(3, 8, n), 2)
    c = (np.arange(n) >= fail).astype(int)
    m = [
        {
            t: round(a[i] + b[i] * t + rng.normal(0, 0.1), 3)
            for t in (np.arange(0, 3, 0.5) if i < read else [0.0])
        }
        for i in range(n)
    ]
    return dict(x=x, c=c, markers=m)


for n, read in ((3, 3), (10, 3), (20, 3), (10, 2), (20, 1)):
    for _ in range(3):
        try:
            m = j.JointPH(sp.Weibull).fit(**data(n, read, n // 2 + 1))
            print(
                "items",
                n,
                "with enough readings",
                read,
                m.maximum,
                np.round(m.params, 3),
                flush=True,
            )
        except Exception as e:
            print("items", n, read, type(e).__name__, str(e)[:110], flush=True)
for one in (1, 2):
    d = data(20, 20, 14)
    e = np.array([None] * 20, dtype=object)
    e[:14] = "wear"
    e[:one] = "shock"
    try:
        m = j.JointPH(sp.Weibull).fit(**d, e=e)
        print(
            "a mode with",
            one,
            "failures",
            m.maximum,
            np.round(m.params, 3),
            flush=True,
        )
    except Exception as ex:
        print("mode", one, type(ex).__name__, str(ex)[:200], flush=True)

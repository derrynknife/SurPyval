import sys
import time, collections
from surpyval.tests.univariate.nonparametric.test_npmle_maximum import *
from surpyval.tests.univariate.nonparametric.test_npmle_maximum import (
    _structure,
    _search,
    _direct,
)

rng = np.random.default_rng(int(sys.argv[1]))
t = time.time()
c = collections.Counter()
while time.time() - t < 40:
    kind = ["none", "left", "right", "exact", "any"][c["n"] % 5]
    c["n"] += 1
    rows = _structure(rng, kind)
    *data, K = rows
    v = npmle_existence(*rows)[0]
    if v not in ("exists", "not unique"):
        continue
    P0, h = _search(rows, rng, 3, 30)
    a = proof.prove(*data, P0[0])
    if a.gap is None:
        c["open", kind] += 1
        continue
    c[a.gap <= 1e-6, kind, v] += 1
    top = _direct(*data, a.p[None])[0] + a.gap
    assert h.max() <= top + 1e-9
    if a.gap > 1e-6 and c["shown"] < 3:
        c["shown"] += 1
        print(np.array(data).T.tolist(), a, P0[0])
print(*c.items(), sep="\n")

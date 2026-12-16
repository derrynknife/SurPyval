# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
import sys

sys.path.insert(0, ".")
import warnings

import numpy as np

import surpyval
from surpyval.tests.conformance import registry as reg

print(surpyval.__file__)
c = reg.CASE_BY_NAME["GoelOkumoto"]
for a in (1e-10, 1e-11, 9e-11, 1e-9):
    m = c.fit(c.data())
    with warnings.catch_warnings(record=True) as w:
        warnings.simplefilter("always")
        r = m.iif_cb(np.array([10.0, 50.0]), alpha_ci=a, method="lr")
    print(a, np.asarray(r)[1], [str(x.message)[:120] for x in w])

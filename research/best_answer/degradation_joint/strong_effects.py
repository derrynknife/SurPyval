"""Strong effects: 7 points a parameter against 21.
``python strong_effects.py WeibullJointPH`` (or ``WeibullJointAFT``)."""

import sys, warnings
import numpy as np
from integral_in_estimates import items
import surpyval as sp
from surpyval.univariate.joint import _likelihood

name = sys.argv[1]
for seed in (1, 2):
    d = items(15, 3.0, 1.0, 2.0, seed)
    out = []
    for p in (7, 21):
        _likelihood.GH_FIT = p
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            try:
                out.append(getattr(sp, name).fit(**d))
            except ValueError as e:
                print(name, seed, p, str(e)[:100])
                break
        print(
            name,
            seed,
            p,
            "%.5f" % out[-1].neg_ll(),
            out[-1].maximum,
            np.round(out[-1].params, 3),
            [str(v.message)[:45] for v in w],
            flush=True,
        )
    if (
        len(out) == 2
        and out[1].maximum == "not proven"
        and len(out[0].params) == len(out[1].params)
    ):
        print(
            "  off se",
            np.round(
                (out[0].params - out[1].params) / out[1].standard_errors(), 3
            ),
            flush=True,
        )

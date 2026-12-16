# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
"""Fresh fit per call; a flagged call at 1e-10 and its neighbours."""

import signal
import sys
import warnings

sys.path.insert(0, ".")
sys.path.insert(0, "scripts/refactor")
import numpy as np
import snapshot as s

import surpyval
from surpyval.tests.conformance import registry as reg

sys.path.insert(0, sys.argv[1])
import compare
from drive_synth import synthetic

print(surpyval.__file__.split("/worktrees/")[1].split("/")[0])
CASES = [  # case, label, side, fname, elem
    ("WeibullAH", "quantile_cb[lr]", "lower", "qf", "[3]"),
    ("WeibullAH", "quantile_cb[lr]", "upper", "qf", "[3]"),
    ("WeibullAH", "cs_cb[lr]", "two-sided", None, ".0[1]"),
    ("WeibullEquivalence", "cb_at_usage[lr]", "upper", None, ".1"),
    (
        "DegradationAnalysis[spline]",
        "induced_cb[lr]",
        "upper",
        "induced_ff",
        "[1]",
    ),
    ("Hypoexponential", "quantile_cb[lr]*", "two-sided", "qf", "[4,0]"),
    ("CoxLewis[frailty=gamma]", "cif_cb[lr]", "two-sided", "cif", "[1,1]"),
    ("GoelOkumoto", "next_failure_sf_cb[lr]", "two-sided", None, ".0[0,0]"),
    ("GoelOkumoto", "expected_events_cb[lr]", "upper", None, ".0[]"),
]
signal.signal(signal.SIGALRM, lambda *a: (_ for _ in ()).throw(TimeoutError()))
for name, label, side, fname, elem in CASES:
    case = reg.CASE_BY_NAME[name]
    spec = next(
        b
        for b in list(case.bounds) + synthetic(case)
        if (b.label or b.name) == label
    )
    out = []
    for a in (1e-9, 1.1e-10, 1e-10, 9e-11, 1e-11):
        s._seed()
        m = case.fit(case.data())
        signal.alarm(120)
        try:
            with warnings.catch_warnings(record=True) as w:
                warnings.simplefilter("always")
                v = s._bound_call(case, spec, m, side, fname, None, a)
            val = dict(compare.flat(s.enc(v))).get(elem)
            out.append(
                f"{a:g}:{val:.7g}{'(W)' if any('converge' in str(x.message) or 'open' in str(x.message) for x in w) else ''}"
            )
        except TimeoutError:
            out.append(f"{a:g}:T/O")
        finally:
            signal.alarm(0)
    print(name, label, side, fname, elem, " ".join(out), flush=True)

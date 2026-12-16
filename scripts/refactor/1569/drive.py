# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
"""Record likelihood-ratio bounds at extreme levels for one registry case.

python drive.py WORKTREE OUTDIR CASE

Reuses the worktree's scripts/refactor/snapshot.py (_bound_call, probe).
One case per process; each call has a 120 s alarm (recorded as timeout,
and the model is refitted so later calls start clean).
"""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

WT = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2])
NAME = sys.argv[3]
sys.path.insert(0, str(WT))
sys.path.insert(0, str(WT / "scripts" / "refactor"))

import snapshot as s  # noqa: E402

import surpyval  # noqa: E402

assert str(Path(surpyval.__file__).resolve()).startswith(
    str(WT)
), surpyval.__file__

import numpy as np  # noqa: E402

from surpyval.tests.conformance import registry as reg  # noqa: E402
from surpyval.tests.conformance.registry_families import Bound  # noqa: E402

# LR_LEVELS="1e-10,0.05" restricts a pass to some levels (in that order).
LEVELS = tuple(
    float(v)
    for v in os.environ.get(
        "LR_LEVELS", "0.05,0.01,1e-6,1e-8,1e-10,1e-12,1e-14"
    ).split(",")
)
LIMIT = 120
SKIP_CASES = {"JointFrailty", "GeneralizedGamma", "GeneralizedF"}


class CallTimeout(BaseException):
    pass


def _alarm(signum, frame):
    raise CallTimeout()


signal.signal(signal.SIGALRM, _alarm)


def synthetic(case):
    """lr bounds for a plain parametric family the registry does not sweep."""
    labels = [b.label for b in case.bounds]
    if case.interface != "univariate" or "param_cb[wald]" not in labels:
        return []
    if any(s._is_lr(b) for b in case.bounds) or case.name.endswith("[MPP]"):
        return []
    xs = np.asarray(case.x, float)
    xs = np.unique(xs[np.isfinite(xs)])
    if xs.size == 0:
        return []
    q = tuple(float(v) for v in np.quantile(xs, [0.25, 0.5, 0.75]))
    on = tuple(f for f in ("sf", "ff", "Hf") if f in case.functions)
    lr = dict(wald=False, nan_ok=True, rtol=1e-3, slow=True)
    out = [
        Bound(
            "cb",
            on=on,
            kwargs={"method": "lr"},
            query=q,
            label="cb[lr]*",
            **lr,
        ),
        Bound(
            "param_cb",
            kind="param",
            kwargs={"method": "lr"},
            label="param_cb[lr]*",
            **lr,
        ),
    ]
    if case.continuous:
        out.append(
            Bound(
                "quantile_cb",
                point="qf",
                kwargs={"method": "lr"},
                query=(0.1, 0.5, 0.9),
                label="quantile_cb[lr]*",
                **lr,
            )
        )
    return out


def main():
    case = reg.CASE_BY_NAME[NAME]
    specs = [b for b in case.bounds if s._is_lr(b) and not b.nightly]
    specs += synthetic(case)
    rec = {"case": NAME, "file": surpyval.__file__, "calls": {}}
    if NAME in SKIP_CASES or not specs:
        rec["skipped"] = True
        OUT.joinpath(f"{NAME}.json").write_text(json.dumps(rec))
        return
    s._seed()

    def fit():
        return s.run(lambda: case.fit(case.data()))

    model, rec["fit"] = fit()
    if model is None:
        OUT.joinpath(f"{NAME}.json").write_text(json.dumps(rec))
        return
    rec["params"] = (
        s.probe(lambda: s._value(model, "params"))
        if hasattr(model, "params")
        else None
    )
    plan = []
    for spec in specs:
        sides = ("two-sided", "lower", "upper") if spec.sides else (None,)
        if spec.kind == "function":
            names = spec.on or (spec.point,)
            causes = case.events if spec.per_cause else (None,)
            curves = [(f, e) for f in names for e in causes]
        else:
            curves = [(None, None)]
        plan.append((spec, sides, curves))
    for alpha in LEVELS:
        for spec, sides, curves in plan:
            for side in sides:
                for fname, event in curves:
                    key = f"{spec.label or spec.name}|{alpha}|{side}|{fname}|{event}"
                    t0 = time.perf_counter()
                    signal.alarm(LIMIT)
                    try:
                        r = s.probe(
                            lambda: s._bound_call(
                                case, spec, model, side, fname, event, alpha
                            )
                        )
                        signal.alarm(0)
                    except CallTimeout:
                        r = {"timeout": True}
                    finally:
                        signal.alarm(0)
                    # probe catches Exception, and CallTimeout is one: a
                    # timeout raised inside is recorded as an exc.
                    if r.get("exc", [""])[0] == "CallTimeout":
                        r = {"timeout": True}
                    r["t"] = time.perf_counter() - t0
                    rec["calls"][key] = r
                    if r.get("timeout"):
                        model, _ = fit()
                    OUT.joinpath(f"{NAME}.json").write_text(json.dumps(rec))
    rec["done"] = True
    OUT.joinpath(f"{NAME}.json").write_text(json.dumps(rec))


main()

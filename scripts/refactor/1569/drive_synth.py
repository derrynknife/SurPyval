# flake8: noqa -- evidence for #1569, run by hand; not package code
# mypy: ignore-errors
import numpy as np
import snapshot as s

from surpyval.tests.conformance.registry_families import Bound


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

"""Band-only likelihood-ratio snapshot: every LR bound of the registry cases
whose kind goes through the band search (function and summary bounds:
cb, quantile_cb, mean_cb, cs_cb, rmst_cb, mrl_cb ...), not param_cb or
coefficients. Per case, a fresh process, records in PARTS/<case>.json.
Run from a worktree root: python record.py PARTS [jobs] [case ...]"""

import json
import multiprocessing
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.join(os.getcwd(), "scripts", "refactor"))
os.environ.update(
    {
        "PYTHONHASHSEED": "0",
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
    }
)


def one(name: str) -> tuple[str, dict, float]:
    import snapshot as s  # type: ignore[import-not-found]

    from surpyval.tests.conformance import registry as reg

    s._seed()
    case = reg.CASE_BY_NAME[name]
    keep = [
        b
        for b in case.bounds
        if s._is_lr(b) and b.kind not in ("param", "coef")
    ]
    out: dict = {}
    if not keep:
        return name, out, 0.0
    model, out["fit"] = s.run(lambda: case.fit(case.data()))
    t0 = time.time()
    if model is not None:
        case_view = type("C", (), {})()
        for k in dir(case):
            if not k.startswith("__"):
                try:
                    setattr(case_view, k, getattr(case, k))
                except Exception:
                    pass
        case_view.bounds = keep
        out["lr"], out["lr-seconds"] = s._lr_bounds(case_view, model)
    return name, out, time.time() - t0


if __name__ == "__main__":
    parts = Path(sys.argv[1])
    parts.mkdir(parents=True, exist_ok=True)
    jobs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    import snapshot as s

    from surpyval.tests.conformance import registry as reg

    names = sys.argv[3:] or [
        n
        for n, c in reg.CASE_BY_NAME.items()
        if any(
            s._is_lr(b) and b.kind not in ("param", "coef") for b in c.bounds
        )
    ]
    todo = [n for n in names if not (parts / f"{n}.json").exists()]
    print(f"{len(names)} band cases, {len(todo)} to do", flush=True)
    ctx = multiprocessing.get_context("fork")
    with ctx.Pool(jobs, maxtasksperchild=1) as pool:
        for name, out, sec in pool.imap_unordered(one, todo):
            tmp = parts / f"{name}.tmp"
            tmp.write_text(json.dumps({"value": out, "seconds": sec}))
            tmp.rename(parts / f"{name}.json")
            print(f"done {name} {sec:.0f}s", flush=True)

#!/usr/bin/env python3
"""The bounds coverage matrix of the documentation
(``docs/Bounds Matrix.rst``): every model of the conformance registry,
every bound function it has, every kind of bound, as the code answers
today.

Three steps, each repeatable:

``collect``
    calls every (case, bound function, kind) of the conformance registry
    (``surpyval/tests/conformance/registry.py``) on the case's own fit
    and records what each call did: returned a bound (finite or not),
    refused it with a ``ValueError`` (and its message), raised something
    else, or was still running at the time limit. One subprocess a case
    (``--jobs`` at a time), a time limit a call (``--timeout``, 60 s; a
    call that does not answer to the alarm is killed and recorded as
    still running), the bootstraps at 5 replicates and seeded, a
    function at the case's first query time, every parameter of a
    ``param_cb``, the default ``alpha_ci``. Results go to one JSON-lines
    file a case under ``--cache``, written call by call, so a run that is
    stopped resumes where it stopped. This step takes an hour or more.

``build``
    joins the calls with what the registry declares
    (``registry_bound_methods.py`` and each case's swept ``Bound``\\ s),
    the evidence the tests hold (see :func:`evidence_index`) and the
    decisions of ``DECISIONS.md`` that close a bound, classifies every
    cell, and writes ``docs/_data/bounds_matrix.json``. Seconds.

``render``
    writes ``docs/Bounds Matrix.rst`` from the JSON alone. ``--check``
    renders it in memory and fails when the committed page differs:
    ``surpyval/tests/test_bounds_matrix.py`` runs it.

    python scripts/bounds_matrix.py collect --cache build/bounds_matrix
    python scripts/bounds_matrix.py build --cache build/bounds_matrix
    python scripts/bounds_matrix.py render
    python scripts/bounds_matrix.py --check

Each cell is one of OFFERED (the call returned a bound), REFUSED (a
``ValueError`` saying why), NOT FEASIBLE (refused, and a decision in
``DECISIONS.md`` closes it) or UNEXPLAINED (anything else: another
exception, no finite number, ``method=`` ignored, still running past the
limit). The page lists the gaps and the disagreements with the registry's
declarations.
"""

from __future__ import annotations

import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
JSON_PATH = ROOT / "docs" / "_data" / "bounds_matrix.json"
PAGE_PATH = ROOT / "docs" / "Bounds Matrix.rst"
TESTS = ROOT / "surpyval" / "tests"

#: The kinds every bound method takes by name (``check_bound_method``).
KINDS = ("wald", "lr", "exact", "bootstrap", "bca", "parametric_bootstrap")
#: A value that is no kind of bound: it must be refused, listing them.
UNKNOWN = "no-such-method"

#: The six groups of the matrix, each with the kinds (``method=`` values,
#: or ``credible`` for a Bayesian fit's ``*_cri``) it gathers. Kinds a
#: bound function offers besides the six are put in the group they are
#: a version of: ``pivotal`` (a pivot's exact distribution, simulated:
#: exact for complete location-scale data), the Jeffreys interval (the
#: equal-tailed interval of the posterior under the Jeffreys prior) and
#: the simultaneous bands' ``hall-wellner`` and ``nair`` (the Wald band's
#: critical values, its own column ``band`` as in the survey).
GROUPS: OrderedDict[str, tuple[str, ...]] = OrderedDict(
    [
        ("wald", ("wald",)),
        ("lr", ("lr",)),
        ("exact", ("exact",)),
        ("bootstrap", ("bootstrap", "parametric_bootstrap")),
        ("bca", ("bca",)),
        ("credible", ("credible",)),
        ("band", ("hall-wellner", "nair")),
    ]
)
GROUP_OF = {kind: group for group, kinds in GROUPS.items() for kind in kinds}
RESAMPLED = ("bootstrap", "bca", "parametric_bootstrap")
N_BOOT = 5

#: The states of a cell.
OFFERED, REFUSED, NOT_FEASIBLE, UNEXPLAINED = (
    "offered",
    "refused",
    "not feasible",
    "unexplained",
)
#: A param_cb of a parameter held fixed (a binomial's n): no bound to
#: give, whatever the kind.
NOT_APPLICABLE = "n/a"


# ---------------------------------------------------------------------------
# collect: the worker, in a subprocess of its own a case
# ---------------------------------------------------------------------------
def _emit(handle, record):
    handle.write(json.dumps(record, sort_keys=True) + "\n")
    handle.flush()


def _summary(value):
    """What a returned bound is: its shape, how many numbers are finite,
    and the numbers themselves (kept in the cache to compare with the
    default method's)."""
    import numpy as np

    if value is None:
        return {"none": True}
    arr = np.asarray(value, dtype=float)
    flat = arr.ravel()
    return {
        "shape": list(arr.shape),
        "size": int(flat.size),
        "finite": int(np.isfinite(flat).sum()),
        "nan": int(np.isnan(flat).sum()),
        "values": [
            float(v) if np.isfinite(v) else repr(float(v)) for v in flat
        ][:32],
    }


def _call_once(case, spec, model, fname, event, part, kwargs, whole=False):
    """One call of ``spec``'s method at the default level, two-sided: at
    the middle time of the case's query (a function; every time of it
    with ``whole``), of parameter ``part`` (a ``param_cb``), with the
    first argument tuple (a summary)."""
    import numpy as np

    from surpyval.tests.conformance import test_options as T
    from surpyval.tests.conformance.registry import WITH_COVARIATES

    method = getattr(model, spec.method)
    kw = dict(kwargs)
    if spec.kind == "function":
        x = T._query(case, spec)
        if spec.on:
            kw["on"] = fname
        if "stratum" in case.call_kwargs:
            kw.setdefault("stratum", case.call_kwargs["stratum"])
        x = np.asarray(x)
        k = len(x) // 2
        args = [x if whole else x[k]]
        if case.interface in WITH_COVARIATES:
            if case.z_style != "paired":
                # one covariate vector a call (a joint model's item)
                args.append(case.Z[0])
            else:
                args.append(case.Z[: len(x)] if whole else case.Z[k])
        if spec.per_cause:
            args.append(event)
        return method(*args, **kw)
    if spec.kind == "param":
        return method(part, **kw)
    if spec.kind == "coef":
        return method(**kw)
    out = method(*spec.query[0], **kw)
    if spec.kind == "rul":
        return out.rul_interval
    if isinstance(out, dict):
        return (out["lower"], out["upper"])
    return out


def _rows(case, model):
    """The rows of a case: (bound function, target, base spec, parts)."""
    import inspect

    from surpyval.tests.conformance import test_options as T

    by_method: dict[str, list] = {}
    for spec in case.bounds:
        by_method.setdefault(spec.method, []).append(spec)
    rows = []
    for name in sorted(by_method):
        specs = by_method[name]
        try:
            params = inspect.signature(getattr(model, name)).parameters
        except (TypeError, ValueError, AttributeError):
            params = {}
        takes = "method" in params
        default = (params["method"].default or "wald") if takes else None
        swept = sorted(
            {str(s.kwargs.get("method", default)) for s in specs if takes}
        )
        variants = sorted(
            {
                json.dumps(
                    {
                        k: v
                        for k, v in s.kwargs.items()
                        if k in ("bound_type", "variance", "interp", "dist")
                    },
                    sort_keys=True,
                )
                for s in specs
            }
            - {"{}"}
        )
        base = specs[0]
        if base.kind == "function":
            targets = []
            for spec in specs:
                for fname, event in T._functions(case, spec):
                    if fname not in [t[0] for t in targets]:
                        targets.append((fname, event, spec))
        else:
            targets = [(None, None, base)]
        for fname, event, spec in targets:
            if base.kind == "function":
                swept = sorted(
                    {
                        str(s.kwargs.get("method", default))
                        for s in specs
                        if takes
                        and fname in [f for f, _ in T._functions(case, s)]
                    }
                )
            # the spec that sweeps each kind, at this target: its query
            # and arguments (a bootstrap's restricted mean needs its tau)
            by_kind = {}
            for other in specs:
                kind = other.kwargs.get("method")
                if kind is None or kind in by_kind:
                    continue
                if base.kind == "function" and fname not in [
                    f for f, _ in T._functions(case, other)
                ]:
                    continue
                by_kind[kind] = other
            if spec.kind == "param":
                try:
                    parts = list(T._parameters(model)[0])
                except Exception:  # noqa: BLE001 - recorded
                    parts = []
            else:
                parts = [""]
            rows.append(
                {
                    "function": name,
                    "target": fname,
                    "event": None if event is None else str(event),
                    "spec": spec,
                    "by_kind": by_kind,
                    "parts": parts,
                    "takes_method": takes,
                    "default": default,
                    "swept": swept,
                    "variants": [json.loads(v) for v in variants],
                    "params": list(params),
                    "kind_of_bound": spec.kind,
                }
            )
    return rows


def _spec_for(row, kind):
    return row["by_kind"].get(kind, row["spec"])


def _kwargs_for(row, kind):
    spec = _spec_for(row, kind)
    kwargs = {
        k: v
        for k, v in spec.kwargs.items()
        if k not in ("method", "n_boot", "random_state", "n_sim")
    }
    if kind is not None and kind != "credible":
        kwargs["method"] = kind
    if kind in RESAMPLED or (kind is None and row["default"] in RESAMPLED):
        if "n_boot" in row["params"]:
            kwargs["n_boot"] = N_BOOT
        if "random_state" in row["params"]:
            kwargs["random_state"] = 0
    return kwargs


def probe_case(name, out_path, timeout):
    """Call every bound of case ``name``, appending to ``out_path``."""
    import warnings

    import numpy as np

    from surpyval.tests.conformance import test_options as T
    from surpyval.tests.conformance.registry import CASE_BY_NAME
    from surpyval.tests.conformance.registry_bound_methods import also_offered

    case = CASE_BY_NAME[name]
    done = set()
    # (function, target, kind) whose call of one parameter ran out of
    # time: the other parameters are not called (a joint model's eight)
    stalled = set()
    seen_case = False
    if os.path.exists(out_path):
        with open(out_path) as handle:
            for line in handle:
                record = json.loads(line)
                if record["type"] == "call":
                    done.add(record["key"])
                    if record.get("status") in ("timeout", "killed"):
                        stalled.add(tuple(record["key"].split("|")[:3]))
                elif record["type"] == "case":
                    seen_case = True
    handle = open(out_path, "a")
    if not seen_case:
        _emit(
            handle,
            {
                "type": "case",
                "case": name,
                "model_class": case.model_class,
                "fitters": list(case.fitters),
                "interface": case.interface,
                "excluded": case.exclude.get("cb_method"),
                "xfail": case.xfail.get("cb_method"),
            },
        )
    if "fit" not in done:
        _emit(handle, {"type": "start", "key": "fit"})
    started = time.perf_counter()
    try:
        with T._time_limit(max(timeout * 5, 300)):
            with warnings.catch_warnings(), np.errstate(all="ignore"):
                warnings.simplefilter("ignore")
                model = case.fit(case.data())
    except T._StillComputing:
        _emit(handle, {"type": "call", "key": "fit", "status": "timeout"})
        _emit(handle, {"type": "done"})
        return
    except Exception as error:  # noqa: BLE001 - recorded
        _emit(
            handle,
            {
                "type": "call",
                "key": "fit",
                "status": "error",
                "error": type(error).__name__,
                "message": str(error)[:2000],
            },
        )
        _emit(handle, {"type": "done"})
        return
    if "fit" not in done:
        _emit(
            handle,
            {
                "type": "call",
                "key": "fit",
                "status": "returned",
                "seconds": round(time.perf_counter() - started, 2),
            },
        )
    try:
        undeclared = T._undeclared(case, model)
    except Exception as error:  # noqa: BLE001 - recorded
        undeclared = [f"(could not list: {type(error).__name__})"]
    not_probed = {}
    for attr, reason in T.NOT_SWEPT.items():
        if attr in dir(model) and not attr.startswith("_"):
            not_probed[attr] = reason
    rows = _rows(case, model)
    if "rows" not in done:
        _emit(
            handle,
            {
                "type": "call",
                "key": "rows",
                "status": "returned",
                "undeclared": undeclared,
                "not_probed": not_probed,
                "rows": [
                    {
                        k: v
                        for k, v in row.items()
                        if k not in ("spec", "params", "by_kind")
                    }
                    | {
                        "also_offered": list(
                            also_offered(case, row["function"])
                        ),
                        "nan_ok": bool(row["spec"].nan_ok),
                        "label": row["spec"].name,
                    }
                    for row in rows
                ],
            },
        )
    _probe_rows(handle, case, model, rows, done, stalled, timeout)
    _emit(handle, {"type": "done"})
    handle.close()


def _probe_rows(handle, case, model, rows, done, stalled, timeout):
    """Call every kind of every row of a case, appending each call."""
    defaults: dict = {}
    for row in rows:
        if row["takes_method"]:
            kinds = [None, *KINDS]
            kinds += [k for k in row["swept"] if k not in KINDS]
            kinds.append(UNKNOWN)
        elif row["function"] == "cri" or row["function"].endswith("_cri"):
            kinds = ["credible"]
        else:
            kinds = [None]
        for kind in kinds:
            for part in row["parts"]:
                key = "|".join(
                    [
                        row["function"],
                        str(row["target"]),
                        str(kind),
                        part,
                    ]
                )
                if key in done:
                    continue
                if (row["function"], str(row["target"]), str(kind)) in stalled:
                    _emit(
                        handle,
                        {
                            "type": "call",
                            "key": key,
                            "status": "skipped",
                            "function": row["function"],
                            "target": row["target"],
                            "kind": kind,
                            "part": part,
                        },
                    )
                    continue
                _emit(handle, {"type": "start", "key": key})
                record = _probe_one(case, model, row, kind, part, timeout)
                if kind is None:
                    defaults[(row["function"], row["target"], part)] = record
                first = defaults.get((row["function"], row["target"], part))
                if (
                    kind in KINDS
                    and row["kind_of_bound"] == "function"
                    and record.get("status") == "returned"
                    and first is not None
                    and first.get("status") == "returned"
                    and _equal_informative(
                        record.get("result"), first.get("result")
                    )
                ):
                    # equal at one time: are they equal at every time?
                    again = _probe_one(
                        case, model, row, kind, part, timeout, whole=True
                    )
                    base = _probe_one(
                        case, model, row, None, part, timeout, whole=True
                    )
                    record["whole_query_equal"] = bool(
                        again.get("status") == "returned"
                        and base.get("status") == "returned"
                        and again["result"].get("values")
                        == base["result"].get("values")
                    )
                record.update(
                    {
                        "type": "call",
                        "key": key,
                        "function": row["function"],
                        "target": row["target"],
                        "kind": kind,
                        "part": part,
                    }
                )
                _emit(handle, record)
                if record.get("status") == "timeout":
                    stalled.add(
                        (row["function"], str(row["target"]), str(kind))
                    )


def _probe_one(case, model, row, kind, part, timeout, whole=False, extra=None):
    import warnings

    import numpy as np

    from surpyval.tests.conformance import test_options as T

    kwargs = _kwargs_for(row, kind)
    kwargs.update(extra or {})
    record: dict[str, Any] = {"kwargs": _jsonable(kwargs)}
    started = time.perf_counter()
    for attempt in range(3):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                with np.errstate(all="ignore"), T._time_limit(timeout):
                    value = _call_once(
                        case,
                        _spec_for(row, kind),
                        model,
                        row["target"],
                        row["event"],
                        part,
                        kwargs,
                        whole,
                    )
        except T._StillComputing:
            record["status"] = "timeout"
        except ValueError as error:
            message = str(error)
            if (
                attempt == 0
                and kind in RESAMPLED
                and "n_boot" in message
                and "n_boot" in kwargs
            ):
                # the smallest replicate count the method takes
                kwargs["n_boot"] = 50
                record["kwargs"] = _jsonable(kwargs)
                continue
            record["status"] = "valueerror"
            record["message"] = message[:4000]
        except Exception as error:  # noqa: BLE001 - recorded
            record["status"] = "error"
            record["error"] = type(error).__name__
            record["message"] = str(error)[:2000]
        else:
            record["status"] = "returned"
            record["result"] = _summary(value)
            if (
                not whole
                and row["kind_of_bound"] == "function"
                and record["result"].get("size")
                and not record["result"]["finite"]
            ):
                # no number at the middle time: every time of the query
                record["at_middle"] = record.pop("result")
                whole = True
                continue
            kept = []
            for w in caught:
                text = f"{w.category.__name__}: {w.message}"
                if text not in kept:
                    kept.append(text[:300])
            record["warnings"] = kept[:3]
        break
    record["seconds"] = round(time.perf_counter() - started, 2)
    return record


def recheck_case(name, out_path, timeout, keys):
    """Call again, at two other levels, the kinds whose bounds equalled
    the default call's: equal at every level is ``method=`` ignored;
    different at one is a coincidence of the level (a step estimate's
    quantile bounds are data times)."""
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME[name]
    model = case.fit(case.data())
    rows = {(r["function"], str(r["target"])): r for r in _rows(case, model)}
    with open(out_path, "a") as handle:
        for key in keys:
            fn, target, kind, part = key.split("|")
            row = rows[(fn, target)]
            equal = {}
            for alpha in (0.2, 0.01):
                got = []
                for asked in (kind, None):
                    spec = _spec_for(row, asked)
                    record = _probe_one(
                        case,
                        model,
                        row,
                        asked,
                        part,
                        timeout,
                        extra={spec.level: alpha},
                    )
                    got.append(record)
                equal[str(alpha)] = bool(
                    all(r.get("status") == "returned" for r in got)
                    and got[0]["result"].get("values")
                    == got[1]["result"].get("values")
                )
            _emit(handle, {"type": "recheck", "key": key, "equal_at": equal})


def _jsonable(value):
    import numpy as np

    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return f"array{list(value.shape)}"
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return repr(value)[:80]


def _finish_killed(out_path, seconds):
    """After a worker was killed: record the call it was in as still
    running past the limit."""
    started, finished = [], set()
    with open(out_path) as handle:
        for line in handle:
            record = json.loads(line)
            if record["type"] == "start":
                started.append(record["key"])
            elif record["type"] == "call":
                finished.add(record["key"])
    pending = [key for key in started if key not in finished]
    if not pending:
        return None
    key = pending[-1]
    parts = key.split("|")
    record = {"type": "call", "key": key, "status": "killed"}
    if len(parts) == 4:
        record.update(
            {
                "function": parts[0],
                "target": None if parts[1] == "None" else parts[1],
                "kind": None if parts[2] == "None" else parts[2],
                "part": parts[3],
                "seconds": seconds,
            }
        )
    with open(out_path, "a") as handle:
        _emit(handle, record)
    return key


def _is_done(path):
    if not path.exists():
        return False
    with open(path) as handle:
        return any(json.loads(line)["type"] == "done" for line in handle)


def collect(args):
    from surpyval.tests.conformance.registry import CASES

    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    names = [
        c.name for c in CASES if not args.only or re.search(args.only, c.name)
    ]
    todo = [n for n in names if not _is_done(cache / _file_name(n))]
    print(f"{len(names)} cases, {len(todo)} to do", flush=True)
    running: dict[str, tuple[subprocess.Popen, float, int]] = {}
    queue = list(todo)
    grace = args.timeout + 30
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["OPENBLAS_NUM_THREADS"] = "1"
    started = time.time()
    while queue or running:
        while queue and len(running) < args.jobs:
            name = queue.pop(0)
            path = cache / _file_name(name)
            proc = subprocess.Popen(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "_worker",
                    name,
                    str(path),
                    str(args.timeout),
                ],
                stdout=subprocess.DEVNULL,
                stderr=open(cache / (_file_name(name) + ".err"), "a"),
                env=env,
                cwd=str(ROOT),
            )
            running[name] = (proc, time.time(), _size(path))
        time.sleep(1)
        for name in list(running):
            proc, since, size = running[name]
            path = cache / _file_name(name)
            if proc.poll() is not None:
                del running[name]
                if not _is_done(path):
                    # crashed (a segfault, an exit): record the call and go on
                    key = _finish_killed(path, None)
                    print(f"  {name}: worker ended in {key}", flush=True)
                    if key is not None and key != "fit":
                        queue.insert(0, name)
                    elif key == "fit" or key is None:
                        with open(path, "a") as handle:
                            _emit(handle, {"type": "done"})
                else:
                    print(
                        f"  {name} done ({time.time() - started:.0f} s)",
                        flush=True,
                    )
                continue
            now = _size(path)
            if now != size:
                running[name] = (proc, time.time(), now)
            elif time.time() - since > (
                grace if _in_call(path) else max(grace * 5, 330)
            ):
                proc.kill()
                proc.wait()
                key = _finish_killed(path, round(time.time() - since))
                print(f"  {name}: killed in {key}", flush=True)
                del running[name]
                if key == "fit":
                    with open(path, "a") as handle:
                        _emit(handle, {"type": "done"})
                else:
                    queue.insert(0, name)
    print(f"collected in {time.time() - started:.0f} s", flush=True)


def recheck(args):
    """Run :func:`recheck_case` on every cell whose bounds equalled the
    default call's (one subprocess a case)."""
    cache = _load_cache(args.cache)
    for name, data in cache.items():
        calls = data["calls"]
        defaults = {
            (r["function"], str(r["target"])): (r["default"],)
            for r in calls.get("rows", {}).get("rows", [])
        }
        keys = []
        for key, call in calls.items():
            if call.get("status") != "returned" or "equal_at" in call:
                continue
            fn, target, kind, part = (key.split("|") + ["", "", "", ""])[:4]
            if kind not in KINDS or not call.get("whole_query_equal", True):
                continue
            if kind in defaults.get((fn, target), ()):
                continue
            first = calls.get(f"{fn}|{target}|None|{part}", {})
            if first.get("status") == "returned" and _equal_informative(
                call.get("result"), first.get("result")
            ):
                keys.append(key)
        if not keys:
            continue
        print(f"  {name}: {len(keys)} to recheck", flush=True)
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "_recheck",
                    name,
                    str(Path(args.cache) / _file_name(name)),
                    str(args.timeout),
                    json.dumps(keys),
                ],
                timeout=args.timeout * 4 * len(keys) + 120,
                cwd=str(ROOT),
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"  {name}: recheck stopped at its limit", flush=True)


def _in_call(path):
    """Whether the worker is in a bound's call (not the fit)."""
    last = None
    if not path.exists():
        return False
    with open(path) as handle:
        for line in handle:
            last = json.loads(line)
    return bool(last and last["type"] == "start" and last["key"] != "fit")


def _size(path):
    try:
        return path.stat().st_size
    except FileNotFoundError:
        return -1


def _file_name(name):
    return re.sub(r"[^\w.-]+", "_", name) + ".jsonl"


# ---------------------------------------------------------------------------
# build: classify, cross-check, find the evidence
# ---------------------------------------------------------------------------
#: The family of each model class, in the order of the page; the same
#: grouping as the maintainer's Bounds Survey, so that the two agree row
#: for row.
FAMILIES = (
    "parametric univariate",
    "regression",
    "non-parametric",
    "semi-parametric",
    "recurrent",
    "multistate / competing risks",
    "copulas / multivariate",
    "degradation",
    "Bayesian",
    "other",
)
FAMILY = {
    "EquivalenceModel": "parametric univariate",
    "InstantlyOccurs": "parametric univariate",
    "MixtureModel": "parametric univariate",
    "NeverOccurs": "parametric univariate",
    "Parametric": "parametric univariate",
    "DiscreteTimeRegressionModel": "regression",
    "DistributionalRegressionModel": "regression",
    "ExcessHazard": "regression",
    "FrailtyModel": "regression",
    "ParametricRegressionModel": "regression",
    "RoystonParmarModel": "regression",
    "NonParametric": "non-parametric",
    "RelativeSurvival": "non-parametric",
    "AalenAdditiveModel": "semi-parametric",
    "AdditiveHazardsModel": "semi-parametric",
    "BuckleyJamesModel": "semi-parametric",
    "CoxAalenModel": "semi-parametric",
    "CoxFrailtyModel": "semi-parametric",
    "CoxMixedEffectsModel": "semi-parametric",
    "CoxNPMLEModel": "semi-parametric",
    "IntervalCoxPHModel": "semi-parametric",
    "LandmarkCox": "semi-parametric",
    "ProportionalOddsModel": "semi-parametric",
    "QuantileRegressionModel": "semi-parametric",
    "RankAFTModel": "semi-parametric",
    "SemiParametricRegressionModel": "semi-parametric",
    "CauseSpecificAndersenGill": "recurrent",
    "CauseSpecificMCF": "recurrent",
    "CauseSpecificNHPP": "recurrent",
    "CauseSpecificProportionalIntensity": "recurrent",
    "JelinskiMorandaModel": "recurrent",
    "JointFrailtyModel": "recurrent",
    "LittlewoodVerrallModel": "recurrent",
    "NonParametricCounting": "recurrent",
    "PanelCountMCF": "recurrent",
    "PanelCountRegression": "recurrent",
    "ParametricRecurrenceModel": "recurrent",
    "ProportionalIntensityModel": "recurrent",
    "RecurrentCoxModel": "recurrent",
    "RenewalModel": "recurrent",
    "SharedFrailtyModel": "recurrent",
    "CompetingRisks": "multistate / competing risks",
    "CompetingRisksProportionalHazards": "multistate / competing risks",
    "FineGrayModel": "multistate / competing risks",
    "MultiState": "multistate / competing risks",
    "MultiStateProportionalHazards": "multistate / competing risks",
    "PanelMultiState": "multistate / competing risks",
    "PanelMultiStateRegression": "multistate / competing risks",
    "ParametricCompetingRisks": "multistate / competing risks",
    "ParametricCompetingRisksRegression": "multistate / competing risks",
    "ParametricMultiState": "multistate / competing risks",
    "ParametricMultiStateRegression": "multistate / competing risks",
    "ParametricPanelMultiState": "multistate / competing risks",
    "ParametricPanelMultiStateRegression": "multistate / competing risks",
    "BivariateNonParametric": "copulas / multivariate",
    "CopulaModel": "copulas / multivariate",
    "DegradationModel": "degradation",
    "DestructiveDegradationModel": "degradation",
    "GammaProcessModel": "degradation",
    "InducedFailureDistribution": "degradation",
    "WienerProcessModel": "degradation",
    "BayesianCauseSpecific": "Bayesian",
    "BayesianCompetingRisks": "Bayesian",
    "BayesianCompetingRisksRegression": "Bayesian",
    "BayesianCox": "Bayesian",
    "BayesianFrailty": "Bayesian",
    "BayesianMixtureCure": "Bayesian",
    "BayesianMultiState": "Bayesian",
    "BayesianMultiStateRegression": "Bayesian",
    "BayesianParametric": "Bayesian",
    "BayesianProportionalIntensity": "Bayesian",
    "BayesianRecurrence": "Bayesian",
    "BayesianRegression": "Bayesian",
    "BayesianRenewal": "Bayesian",
    "BayesianRoystonParmar": "Bayesian",
    "BayesianZeroInflated": "Bayesian",
    "JointModel": "other",
    "RandomSurvivalForest": "other",
    "SurvivalTree": "other",
}

#: What a likelihood is there to work with, by family: whether a missing
#: kind is feasible (see :func:`feasibility`).
LIKELIHOOD = {
    "parametric univariate": "parametric",
    "regression": "parametric",
    "recurrent": "parametric",
    "multistate / competing risks": "parametric",
    "copulas / multivariate": "parametric",
    "degradation": "parametric",
    "non-parametric": "non-parametric",
    "semi-parametric": "semi-parametric",
    "Bayesian": "posterior",
    "other": "none",
}
#: Classes whose estimate is not a parametric likelihood's although
#: their family's is.
NOT_PARAMETRIC = {
    "CompetingRisks": "non-parametric",
    "MultiState": "non-parametric",
    "CauseSpecificMCF": "non-parametric",
    "NonParametricCounting": "non-parametric",
    "PanelCountMCF": "non-parametric",
    "BivariateNonParametric": "non-parametric",
    "RelativeSurvival": "non-parametric",
    "CauseSpecificAndersenGill": "semi-parametric",
    "RecurrentCoxModel": "semi-parametric",
    "PanelCountRegression": "semi-parametric",
    "FineGrayModel": "semi-parametric",
    "MultiStateProportionalHazards": "semi-parametric",
    "CompetingRisksProportionalHazards": "semi-parametric",
    "DestructiveDegradationModel": "parametric",
    "RandomSurvivalForest": "none",
    "SurvivalTree": "none",
}

#: The reasons ``check_bound_method`` gives where a method gives none of
#: its own: the bound is not built (a gap), not refused by design.
GENERIC_REASONS = (
    "a variance of the estimate is not built for it",
    "a likelihood-ratio search is not built for it",
    "a bootstrap is not built for it",
    "no closed-form (exact) interval is built for it",
    "is not built for this bound",
    "method='bca' is offered by the bootstrap bounds of",
)

#: How DECISIONS.md names each kind.
KIND_WORDS = {
    "wald": r"\bWald\b|delta method",
    "lr": r"likelihood[- ]ratio|method='lr'|\bprofile",
    "exact": r"\bexact\b",
    "bootstrap": r"bootstrap",
    "bca": r"\bBCa\b|'bca'",
    "parametric_bootstrap": r"parametric bootstrap|'parametric_bootstrap'",
}


def _load_cache(cache):
    cases = OrderedDict()
    for path in sorted(Path(cache).glob("*.jsonl")):
        meta: dict[str, Any] = {}
        calls: dict[str, dict] = {}
        with open(path) as handle:
            for line in handle:
                record = json.loads(line)
                if record["type"] == "case":
                    meta = record
                elif record["type"] == "call":
                    calls[record["key"]] = record
                elif record["type"] == "recheck" and record["key"] in calls:
                    calls[record["key"]]["equal_at"] = record["equal_at"]
        if meta:
            cases[meta["case"]] = {"meta": meta, "calls": calls}
    return cases


def _short(dotted):
    return dotted.rsplit(".", 1)[-1]


def _equal_informative(a, b):
    """Whether two returned bounds are exactly equal where equality says
    something (``test_options._same_informative_bounds``'s rule): finite,
    an interval with some width, not whole numbers."""
    if not a or not b or a.get("shape") != b.get("shape"):
        return False
    va, vb = a.get("values"), b.get("values")
    if not va or len(va) != a.get("size") or va != vb:
        return False
    if any(isinstance(v, str) for v in va) or a["shape"][-1:] != [2]:
        return False
    if va[0] == va[1] or all(float(v).is_integer() for v in va):
        return False
    return True


#: Refusals that a decision in DECISIONS.md closes: (model class,
#: bound function or ``"*"``, kind) -> the decision's heading. Reviewed
#: by hand from the candidates ``build`` prints (a decision that names
#: the model, the kind and a refusal); a heading is cited only where the
#: decision says the kind is not to be built, or cannot be, for that
#: model.
_REASONS_1637C = (
    "Refusal reasons: a source for each, and two reasons corrected "
    "(11 Dec 2026, #1637 part c)"
)
CLOSED_BY_DECISION: dict[tuple[str, str, str], str] = {
    # the case's or the class's name, the bound function, the kind
    ("Beta4", "*", "lr"): (
        "A Beta4 fit with no finite maximum refuses its likelihood-ratio "
        "bounds (17 Dec 2026, #1862)"
    ),
    ("CopulaModel", "*", "lr"): (
        "Copula profile-likelihood bounds (11 Dec 2026, #1636)"
    ),
    ("DegradationModel", "cb", "lr"): (
        "Degradation bounds (11 Dec 2026, #1633 part c1)"
    ),
    ("AalenAdditiveModel", "*", "lr"): _REASONS_1637C,
    ("CoxAalenModel", "*", "lr"): _REASONS_1637C,
    ("BuckleyJamesModel", "*", "lr"): _REASONS_1637C,
    ("RankAFTModel", "*", "lr"): _REASONS_1637C,
    ("QuantileRegressionModel", "*", "lr"): _REASONS_1637C,
    ("QuantileRegressionModel", "*", "wald"): _REASONS_1637C,
    ("CompetingRisks[interval]", "cb", "lr"): _REASONS_1637C,
    ("CompetingRisks[interval]", "cb", "wald"): _REASONS_1637C,
    ("MultiStateProportionalHazards[reset]", "cb", "wald"): _REASONS_1637C,
    ("CoxPH[interval]", "cb", "wald"): (
        "No Wald bound on the CoxNPMLE curves (10 Dec 2026, #1641 part d)"
    ),
    ("CoxPH[interval, causes]", "cb", "wald"): (
        "No Wald bound on the CoxNPMLE curves (10 Dec 2026, #1641 part d)"
    ),
    ("Turnbull", "*", "lr"): (
        "Empirical-likelihood bounds of the non-parametric estimates "
        "(10 Dec 2026, #1638)"
    ),
    ("JelinskiMorandaModel", "*", "bootstrap"): (
        "The parametric bootstrap, `method='parametric_bootstrap'` "
        "(12 Dec 2026, #1730)"
    ),
    ("LittlewoodVerrallModel", "*", "bootstrap"): (
        "The parametric bootstrap, `method='parametric_bootstrap'` "
        "(12 Dec 2026, #1730)"
    ),
}


def closing_decision(case, cls, function, kind):
    """The DECISIONS.md heading that closes ``kind`` on ``function`` of
    case ``case`` (of class ``cls``), or None."""
    for name in (case, cls):
        for fn in (function, "*"):
            found = CLOSED_BY_DECISION.get((name, fn, kind))
            if found:
                return found
    return None


def _decisions(path):
    """The rows of DECISIONS.md tables, each with its heading."""
    rows, heading = [], ""
    for line in Path(path).read_text().splitlines():
        if line.startswith("### "):
            heading = line[4:].strip()
        elif line.startswith("| ") and not line.startswith("| Decision"):
            if set(line) <= set("|- "):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split(" | ")]
            status = cells[-1] if len(cells) >= 4 else ""
            rows.append({"heading": heading, "text": line, "status": status})
    return rows


def _decision_for(decisions, names, kind, function):
    """The heading of a decision that closes ``kind`` for one of
    ``names`` (the model's class and fitters): one that names the model,
    the kind and a refusal, and is neither open nor a gap."""
    words = re.compile(KIND_WORDS[kind], re.IGNORECASE)
    pattern = re.compile(
        r"(?<![\w.])(?:" + "|".join(re.escape(n) for n in names) + r")\b"
    )
    for row in decisions:
        text = row["text"]
        if row["status"].startswith(("open", "gap", "changed")):
            continue
        if "refus" not in text or not words.search(text):
            continue
        if not pattern.search(text):
            continue
        if function not in text and "every bound" not in text:
            continue
        return row["heading"]
    return None


#: Words that mark a test as checking against an independent reference.
REFERENCE = re.compile(
    r"\breference\b|\bR's\b|\bR \w+ package|survival::|\bflexsurv|"
    r"\blifelines\b|\bmpmath\b|\bFraction\b|closed[- ]form|"
    r"\bWeibullR\b|\breda\b|\btimereg\b|\bmstate\b|\bcmprsk\b|"
    r"\bMeeker\b|\bLawless\b|\bNelson \(|\bKlein\b|\bCollett\b|"
    r"\bpublished\b|\btextbook\b|\bClopper|\bCrow \(|\bstatsmodels\b|"
    r"\bby hand\b|\bindependent\b|\bbrute[- ]force\b",
    re.IGNORECASE,
)


def evidence_index(functions, kinds):
    """Each test function outside the conformance suite that calls a
    bound function by name: (path, test, function, kind or None for the
    default, the names it mentions, whether it is a calibration study,
    whether it marks an independent reference).

    Read from the source (``ast``), not run: a call ``m.cb(...,
    method='lr')`` gives kind ``'lr'``; a ``method=`` that is a variable
    gives every kind written as a string in the test and its decorators;
    no ``method=`` gives the default. The names a test mentions are the
    identifiers and strings in it and in its module's top level (where
    the fixtures are fitted). A heuristic, so the page lists where each
    piece of evidence is.
    """
    index = []
    for path in sorted(TESTS.rglob("test_*.py")):
        rel = path.relative_to(ROOT).as_posix()
        if "/conformance/" in rel:
            continue
        try:
            source = path.read_text()
            tree = ast.parse(source)
        except (SyntaxError, UnicodeDecodeError):
            continue
        top = set()
        for node in tree.body:
            if isinstance(node, ast.FunctionDef) and node.name.startswith(
                "test"
            ):
                continue
            # the fixtures, helpers and data at the top level
            top |= _names(node)
        calibration = "/calibration/" in rel
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            if not node.name.startswith("test"):
                continue
            text = ast.get_source_segment(source, node) or ""
            for deco in node.decorator_list:
                text += "\n" + (ast.get_source_segment(source, deco) or "")
            consts = {
                c.value
                for c in ast.walk(node)
                if isinstance(c, ast.Constant) and isinstance(c.value, str)
            }
            for deco in node.decorator_list:
                consts |= {
                    c.value
                    for c in ast.walk(deco)
                    if isinstance(c, ast.Constant) and isinstance(c.value, str)
                }
            mentioned = _names(node) | top | consts
            if "refus" in node.name:
                # a test of a refusal checks no bound
                continue
            raising = _raising_lines(node)
            reference = bool(REFERENCE.search(text)) or "reference" in rel
            for call in ast.walk(node):
                if not isinstance(call, ast.Call) or call.lineno in raising:
                    continue
                called = _called(call, functions, consts)
                if not called:
                    continue
                found = [None]
                for kw in call.keywords:
                    if kw.arg != "method":
                        continue
                    if isinstance(kw.value, ast.Constant):
                        found = [str(kw.value.value).lower()]
                    else:
                        found = sorted(k for k in consts if k in kinds)
                for kind, fn in [(k, f) for k in found for f in called]:
                    index.append(
                        {
                            "path": rel,
                            "test": node.name,
                            "function": fn,
                            "kind": kind,
                            "names": mentioned,
                            "calibration": calibration,
                            "reference": reference,
                        }
                    )
    return index


def _called(call, functions, consts):
    """The bound functions a call calls: ``m.cb(...)``, or
    ``getattr(m, name)(...)`` with the name written or parametrized."""
    func = call.func
    if isinstance(func, ast.Attribute):
        return [func.attr] if func.attr in functions else []
    if (
        isinstance(func, ast.Call)
        and getattr(func.func, "id", "") == "getattr"
        and len(func.args) >= 2
    ):
        name = func.args[1]
        if isinstance(name, ast.Constant):
            return [name.value] if name.value in functions else []
        return sorted(c for c in consts if c in functions)
    return []


def _raising_lines(node):
    """The lines inside a ``with pytest.raises(...)`` block of ``node``."""
    lines = set()
    for sub in ast.walk(node):
        if not isinstance(sub, ast.With):
            continue
        for item in sub.items:
            call = item.context_expr
            if isinstance(call, ast.Call) and getattr(
                call.func, "attr", getattr(call.func, "id", "")
            ) in ("raises", "warns_or_raises"):
                end = sub.end_lineno or sub.lineno
                lines |= set(range(sub.lineno, end + 1))
    return lines


def _names(node):
    out = set()
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name):
            out.add(sub.id)
        elif isinstance(sub, ast.Attribute):
            out.add(sub.attr)
        elif isinstance(sub, ast.Constant) and isinstance(sub.value, str):
            out.update(re.findall(r"[A-Za-z_]\w*", sub.value))
    return out


def _evidence(index, names, function, kind, default):
    """(sub-state, locations) of an offered cell."""
    coverage, reference = [], []
    for item in index:
        if item["function"] != function:
            continue
        asked = default if item["kind"] is None else item["kind"]
        if asked != kind or not (names & item["names"]):
            continue
        where = f"{item['path']}::{item['test']}"
        if item["calibration"]:
            coverage.append(where)
        elif item["reference"]:
            reference.append(where)
    if reference:
        return "reference-tested", sorted(set(reference))[:2]
    if coverage:
        return "coverage study", sorted(set(coverage))[:2]
    return "no independent reference found", []


def _default_kind(calls, prefix, row):
    """The kind the default call gives: the signature's default where it
    names one, else the kind whose bounds the default call's equal (a
    probability's param_cb defaults to Clopper-Pearson's exact)."""
    if row["default"] not in (None, "wald"):
        return row["default"]
    order = ["wald", *[k for k in KINDS if k != "wald"], *row["swept"]]
    for part in row["parts"] or [""]:
        first = calls.get(f"{prefix}None|{part}", {})
        values = (first.get("result") or {}).get("values")
        if (
            first.get("status") != "returned"
            or not values
            or len(set(map(str, values))) < 2
        ):
            # (a fixed parameter's [5, 5] tells no kind from another)
            continue
        for kind in order:
            other = calls.get(f"{prefix}{kind}|{part}", {})
            if (
                other.get("status") == "returned"
                and (other.get("result") or {}).get("values") == values
            ):
                return kind
        break
    return row["default"]


def _part_default(calls, prefix, row, part):
    """The kind whose bounds of parameter ``part`` the default call's
    equal, or None."""
    first = calls.get(f"{prefix}None|{part}", {})
    values = (first.get("result") or {}).get("values")
    if first.get("status") != "returned" or not values:
        return None
    if len(set(map(str, values))) < 2:
        return None
    for kind in ["wald", *[k for k in KINDS if k != "wald"], *row["swept"]]:
        other = calls.get(f"{prefix}{kind}|{part}", {})
        if (
            other.get("status") == "returned"
            and (other.get("result") or {}).get("values") == values
        ):
            return kind
    return None


def _reason(message):
    """The why of a refusal: the clause after "has no ... bound", or the
    message after the list of values ``check_option`` gives."""
    found = re.search(r"has no [^:]*?bound[^:]*?: (.*?)(?:\. Use |$)", message)
    if found:
        text = found.group(1)
    else:
        text = re.sub(r"^'method' must be .*?; got [^.]*?\.\s*", "", message)
    text = " ".join(text.split())
    return text[:200] + ("..." if len(text) > 200 else "")


def _classify(call, row, default_call, problem_of):
    """The state of one call: (state, sub-state, detail)."""
    status = call.get("status")
    kind = call.get("kind")
    if status == "returned":
        result = call.get("result") or {}
        if result.get("none"):
            return UNEXPLAINED, "returned None", ""
        values = result.get("values") or []
        first = (default_call or {}).get("result") or {}
        if (
            row["kind_of_bound"] == "param"
            and result.get("finite") == 2
            and len(values) == 2
            and values[0] == values[1]
            and first.get("finite") == 2
            and first["values"][0] == first["values"][1]
        ):
            # a parameter held fixed: [v, v] whatever the kind
            return NOT_APPLICABLE, "a fixed parameter", ""
        if not result.get("finite") and not result.get("nan"):
            # every number infinite: an infinite estimate (a
            # limited-failure population's mean) or a region open to the
            # edge of the space, an honest answer
            return OFFERED, "infinite", ""
        if not result.get("finite"):
            what = "returned no finite number (NaN)"
            if row.get("nan_ok"):
                what += "; the registry documents NaN in places"
            if call.get("warnings"):
                what += ", with a warning"
            else:
                what += ", with no warning"
            detail = json.dumps(result.get("values")[:4])
            if call.get("warnings"):
                detail += "; " + call["warnings"][0][:200]
            return UNEXPLAINED, what, detail
        if (
            kind in KINDS
            and kind != row["default"]
            and default_call
            and default_call.get("status") == "returned"
            and _equal_informative(result, default_call.get("result"))
            and call.get("whole_query_equal", True)
            and all(call.get("equal_at", {}).values())
        ):
            return (
                UNEXPLAINED,
                f"returned exactly the default ({row['default']}) bounds",
                json.dumps(result.get("values")),
            )
        return OFFERED, "", ""
    if status == "valueerror":
        message = call.get("message", "")
        generic = any(g in message for g in GENERIC_REASONS)
        problem = problem_of(message, kind) if kind in KINDS else None
        sub = "not built" if generic else "by design"
        return REFUSED, sub, problem or ""
    if status in ("timeout", "killed"):
        return "slow", f"still running after {TIMEOUT:g} s", ""
    if status == "skipped":
        return (
            "slow",
            "not called: another parameter's call ran out of time",
            "",
        )
    if status == "error":
        return (
            UNEXPLAINED,
            f"raised {call.get('error')}",
            call.get("message", "")[:300],
        )
    return UNEXPLAINED, f"not called ({status})", ""


TIMEOUT = 60.0
STATE_ORDER = (OFFERED, REFUSED, NOT_FEASIBLE, "slow", UNEXPLAINED)


def _merge(parts):
    """One cell from a param_cb's calls, one a parameter (a fixed
    parameter's left out)."""
    estimated = [p for p in parts if p[0] != NOT_APPLICABLE]
    parts = estimated or parts[:1]
    states = [p[0] for p in parts]
    for state in (UNEXPLAINED, "slow"):
        if state in states:
            bad = [p for p in parts if p[0] == state]
            return bad[0][:3] + ([p[3] for p in bad],)
    if all(s == OFFERED for s in states):
        return parts[0][:3] + ([],)
    if OFFERED in states:
        refused = [p[3] for p in parts if p[0] != OFFERED]
        return (OFFERED, "", "", refused)
    return parts[0][:3] + ([],)


class _Builder:
    """The JSON from the cached calls, a case, a row and a cell at a
    time."""

    def __init__(self, cache, refusal_problem):
        self.cache = cache
        self.refusal_problem = refusal_problem
        self.decisions = _decisions(ROOT / "DECISIONS.md")
        functions, extra = set(), set()
        for data in cache.values():
            for row in data["calls"].get("rows", {}).get("rows", []):
                functions.add(row["function"])
                extra |= set(row["swept"])
        self.index = evidence_index(functions, set(KINDS) | extra)
        self.reasons: list[str] = []
        self._reason_id: dict[str, int] = {}
        #: refusals by design that DECISIONS.md may close, for review
        self.candidates: set[tuple] = set()
        #: the tests a cell's evidence is in, by index
        self.locations: list[str] = []
        self._location_id: dict[str, int] = {}
        self.current = ""

    def locate(self, where):
        """The index of a test (``path::test``) in ``locations``."""
        if where not in self._location_id:
            self._location_id[where] = len(self.locations)
            self.locations.append(where)
        return self._location_id[where]

    def keep(self, text):
        if text not in self._reason_id:
            self._reason_id[text] = len(self.reasons)
            self.reasons.append(text)
        return self._reason_id[text]

    def case(self, name, data):
        meta, calls = data["meta"], data["calls"]
        cls = _short(meta["model_class"])
        entry: dict[str, Any] = {
            "case": name,
            "model_class": cls,
            "family": FAMILY.get(cls, "other"),
            "fitters": meta["fitters"],
        }
        if meta.get("excluded"):
            entry["cb_method_excluded"] = meta["excluded"]
        fit = calls.get("fit", {})
        if fit.get("status") != "returned":
            entry["fit"] = (
                f"{fit.get('status')}: {fit.get('error', '')} "
                f"{fit.get('message', '')}"
            ).strip()[:300]
            entry["rows"] = []
            return entry
        listing = calls.get("rows", {})
        if listing.get("undeclared"):
            entry["undeclared"] = listing["undeclared"]
        entry["not_probed"] = sorted(listing.get("not_probed", {}))
        names = {cls} | {_short(f) for f in meta["fitters"]}
        self.current = name
        entry["rows"] = [
            self.row(row, calls, cls, names) for row in listing.get("rows", [])
        ]
        return entry

    def row(self, row, calls, cls, names):
        fn, target = row["function"], row["target"]
        prefix = f"{fn}|{target}|"
        out: dict[str, Any] = {
            "function": fn,
            "target": target,
            "kind_of_bound": row["kind_of_bound"],
            "takes_method": row["takes_method"],
            "default": row["default"],
            "declared": sorted(
                set(_swept_at(self.current, fn, target, row))
                | set(row["also_offered"])
            ),
            "declared_any": sorted(
                set(_swept_at(self.current, fn, None, row))
                | set(row["also_offered"])
            ),
            "cells": {},
        }
        if row["variants"]:
            out["variants"] = row["variants"]
        if row.get("event") is not None:
            out["event"] = row["event"]
        if row["takes_method"]:
            out["default"] = _default_kind(calls, prefix, row)
            kinds = [*KINDS] + [k for k in row["swept"] if k not in KINDS]
        elif fn == "cri" or fn.endswith("_cri"):
            kinds = ["credible"]
        else:
            kinds = [None]
        for kind in kinds:
            cell = self.cell(row, out, calls, prefix, kind, cls, names)
            if cell is not None:
                out["cells"][str(kind) if kind else "default"] = cell
        unknown = _unknown_method(calls, prefix, row["parts"])
        if unknown:
            out["unknown_method"] = unknown
        return out

    def cell(self, row, out, calls, prefix, kind, cls, names):
        parts, texts, messages = [], {}, {}
        for part in row["parts"]:
            call = calls.get(f"{prefix}{kind}|{part}")
            if call is None:
                parts.append((UNEXPLAINED, "not called (no record)", "", part))
                continue
            # (the default may differ by parameter, as documented for a
            # Littlewood-Verrall fit's: the likelihood ratio on alpha, Wald
            # on the betas)
            own = _part_default(calls, prefix, row, part)
            state = _classify(
                call,
                out if own is None else {**out, "default": own},
                calls.get(f"{prefix}None|{part}"),
                self.refusal_problem,
            )
            if state[0] == REFUSED and kind in KINDS:
                cited = closing_decision(
                    self.current, cls, row["function"], kind
                )
                if cited:
                    state = (NOT_FEASIBLE, cited, state[2])
                elif state[1] == "by design":
                    found = _decision_for(
                        self.decisions, sorted(names), kind, row["function"]
                    )
                    if found:
                        self.candidates.add(
                            (cls, row["function"], kind, found)
                        )
            parts.append((*state, part))
            if state[0] in (UNEXPLAINED, "slow"):
                texts[part] = _call_text(row, call, part)
            if call.get("status") == "valueerror":
                messages[part] = call["message"]
        if not parts:
            return None
        state, sub, detail, refused_parts = _merge(parts)
        cell: dict[str, Any] = {"state": state}
        if sub:
            cell["sub"] = sub
        if detail:
            cell["detail"] = self.keep(detail)
        if refused_parts:
            cell["refused_for"] = refused_parts
        if state in (UNEXPLAINED, "slow"):
            cell["call"] = next(iter(texts.values()), "")
        if messages and state in (REFUSED, NOT_FEASIBLE):
            cell["reason"] = self.keep(_reason(next(iter(messages.values()))))
        if state == OFFERED:
            evidence, where = _evidence(
                self.index,
                names,
                row["function"],
                kind or "",
                out["default"] or "credible",
            )
            cell["evidence"] = evidence
            if where:
                cell["where"] = [self.locate(w) for w in where]
        return cell


def _swept_at(case_name, function, target, row):
    """The kinds the registry's bounds of ``function`` sweep at ``target``
    (one ``on=`` of several: a complete sample's exact cb sweeps sf, ff
    and Hf, not hf)."""
    from surpyval.tests.conformance import test_options as T
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME.get(case_name)
    if case is None or not row["takes_method"]:
        return row["swept"]
    swept = set()
    for spec in case.bounds:
        if spec.method != function:
            continue
        if (
            target is not None
            and spec.kind == "function"
            and target not in [f for f, _ in T._functions(case, spec)]
        ):
            continue
        swept.add(str(spec.kwargs.get("method", row["default"])))
    return sorted(swept)


def _unknown_method(calls, prefix, parts):
    """What ``method='no-such-method'`` did, where it was not refused."""
    for part in parts:
        unknown = calls.get(f"{prefix}{UNKNOWN}|{part}")
        if unknown is None or unknown.get("status") == "valueerror":
            continue
        where = f" (parameter {part!r})" if part else ""
        if unknown.get("status") == "returned":
            return "returned a bound" + where
        if unknown.get("status") in ("timeout", "killed"):
            return "still running at the limit, not refused" + where
        return (
            f"raised {unknown.get('error')}{where}: "
            f"{unknown.get('message', '')[:200]}"
        )
    return None


def build(args):
    from surpyval.tests.conformance import test_options as T

    global TIMEOUT
    TIMEOUT = args.timeout
    builder = _Builder(_load_cache(args.cache), T._refusal_problem)
    out_cases = [
        builder.case(name, data) for name, data in builder.cache.items()
    ]
    data = {
        "about": (
            "The bounds coverage matrix: every case of the conformance "
            "registry, every bound function it declares, every kind of "
            "bound, as the code answered when called. Written by "
            "scripts/bounds_matrix.py build; docs/Bounds Matrix.rst is "
            "rendered from it."
        ),
        "commit": args.commit or _git("rev-parse", "HEAD"),
        "date": args.date or time.strftime("%Y-%m-%d"),
        "settings": {
            "timeout_seconds": TIMEOUT,
            "n_boot": N_BOOT,
            "random_state": 0,
            "alpha_ci": "the default",
            "query": (
                "a function at the middle time of the case's query (every "
                "time of it where the middle gives no finite number); "
                "param_cb of every parameter; a summary with the first "
                "argument tuple"
            ),
        },
        "kinds": list(KINDS),
        "groups": {g: list(k) for g, k in GROUPS.items()},
        "families": list(FAMILIES),
        "reasons": builder.reasons,
        "locations": builder.locations,
        "cases": out_cases,
    }
    data["lists"] = _lists(data)
    data["survey_view"] = survey_view(data)
    data["totals"] = _totals(data)
    JSON_PATH.parent.mkdir(parents=True, exist_ok=True)
    JSON_PATH.write_text(dump(data))
    print(f"wrote {JSON_PATH.relative_to(ROOT)}")
    if builder.candidates:
        print(
            "Refusals by design that a decision in DECISIONS.md may close "
            "(review, and add to CLOSED_BY_DECISION those it does):"
        )
        for item in sorted(builder.candidates):
            print("  " + " | ".join(item))


def dump(data):
    """The JSON, indented to the rows: a case's row (its cells) and a list
    item are one line each, so a change shows as the lines it changes."""
    lines = ["{"]
    keys = list(data)
    for n, key in enumerate(keys):
        end = "," if n < len(keys) - 1 else ""
        value = data[key]
        head = f" {json.dumps(key)}: "
        if key == "cases":
            lines.append(head + "[")
            for m, case in enumerate(value):
                rows = case["rows"]
                rest = {k: v for k, v in case.items() if k != "rows"}
                text = json.dumps(rest, separators=(",", ":"))[:-1]
                lines.append(f'  {text},"rows":[')
                for r, row in enumerate(rows):
                    comma = "," if r < len(rows) - 1 else ""
                    lines.append(
                        "   " + json.dumps(row, separators=(",", ":")) + comma
                    )
                lines.append("  ]}" + ("," if m < len(value) - 1 else ""))
            lines.append(" ]" + end)
        elif key in ("lists", "survey_view"):
            lines.append(head + "{")
            inner = list(value)
            for i, name in enumerate(inner):
                items = value[name]
                comma = "," if i < len(inner) - 1 else ""
                if isinstance(items, list):
                    lines.append(f"  {json.dumps(name)}: [")
                    for j, item in enumerate(items):
                        lines.append(
                            "   "
                            + json.dumps(item, separators=(",", ":"))
                            + ("," if j < len(items) - 1 else "")
                        )
                    lines.append("  ]" + comma)
                else:
                    lines.append(
                        f"  {json.dumps(name)}: {json.dumps(items)}" + comma
                    )
            lines.append(" }" + end)
        else:
            lines.append(head + json.dumps(value) + end)
    lines.append("}")
    return "\n".join(lines) + "\n"


def _git(*args):
    try:
        return subprocess.run(
            ["git", *args], cwd=ROOT, capture_output=True, text=True
        ).stdout.strip()
    except OSError:
        return ""


def _call_text(row, call, part):
    """The call, as a user would write it, at the case's query."""
    fn = row["function"]
    args = []
    kind_of = row["kind_of_bound"]
    if kind_of == "function":
        args.append("x")
        if row.get("event") is not None:
            pass
    elif kind_of == "param":
        args.append(repr(part))
    elif kind_of in ("summary", "rul"):
        args.append("*args")
    kwargs = dict(call.get("kwargs") or {})
    if row.get("target") is not None and kind_of == "function":
        if fn not in ("quantile_cb",) and row["target"] not in ("qf",):
            kwargs.setdefault("on", row["target"])
    text = ", ".join(args + [f"{k}={v!r}" for k, v in sorted(kwargs.items())])
    return f"model.{fn}({text})"


# ---------------------------------------------------------------------------
# The lists of the page
# ---------------------------------------------------------------------------
KIND_VALUE = {
    "wald": 0,
    "lr": 1,
    "bootstrap": 2,
    "bca": 3,
    "parametric_bootstrap": 4,
    "exact": 5,
}
LEVELS = ("high", "medium", "low")
#: Families with a pivot or closed form for an exact interval (the
#: fitter's short name), and the pivot.
EXACT_PIVOT = {
    "Exponential": "2 T / theta is chi-squared (time or failure censored)",
    "Normal": "Student's t and chi-squared for complete data",
    "LogNormal": "Student's t and chi-squared on the logs, complete data",
    "Weibull": "Lawless's conditional pivot (complete or type II)",
    "Gumbel": "Lawless's conditional pivot (complete or type II)",
    "Poisson": "the Garwood (chi-squared) interval",
    "Binomial": "Clopper-Pearson",
    "Bernoulli": "Clopper-Pearson",
    "Geometric": "the negative-binomial tail (Clopper-Pearson's)",
    "HPP": "the Garwood interval on the count",
    "CrowAMSAA": "Crow's (1982) interval at the end of a test",
}


#: A refusal by design whose reason is a mathematical one: the kind
#: cannot be had for this estimate (a cube-root limit, no likelihood to
#: profile, a non-regular family, a fit that is no likelihood's maximum),
#: so the refusal is no gap.
INFEASIBLE = re.compile(
    r"n\^\(1/3\)|not asymptotically normal|non-regular|"
    r"no likelihood|not a maximum|not maximum-likelihood|"
    r"not a maximum-likelihood|estimating equation|least[- ]squares|"
    r"no likelihood-ratio limit|not chi-squared|pseudo-likelihood|"
    r"carries no parameter covariance|not monotone in the parameter|"
    r"no pivot|is for complete|type II censored|one campaign|"
    r"Only MLE has|the two-stage|singular|no finite maximum|unbounded",
    re.IGNORECASE,
)


def likelihood_of(cls):
    return NOT_PARAMETRIC.get(cls) or LIKELIHOOD.get(
        FAMILY.get(cls, "other"), "none"
    )


def feasibility(cls, names, function, kind):
    """Whether a kind of bound missing from a bound function is feasible,
    as (level, reason), or None: the judgement behind the gap list."""
    lik = likelihood_of(cls)
    if function == "band" or lik in ("posterior", "none"):
        return None
    if kind == "exact":
        if cls not in ("Parametric", "ParametricRecurrenceModel"):
            # (a regression's, a copula's or a frailty's margin is no
            # pivot of the model's)
            return None
        pivots = [EXACT_PIVOT[n] for n in sorted(names) if n in EXACT_PIVOT]
        if pivots:
            return "medium", f"a pivot exists: {pivots[0]}"
        return None
    if lik == "parametric":
        return {
            "wald": ("high", "a likelihood with a Hessian: the delta method"),
            "lr": ("high", "a likelihood to profile"),
            "bootstrap": ("high", "refit on units resampled"),
            "bca": ("high", "the case bootstrap with a jackknife"),
            "parametric_bootstrap": (
                "medium",
                "simulate from the fit and refit",
            ),
        }[kind]
    if lik == "non-parametric":
        return {
            "wald": ("high", "a Greenwood-type variance"),
            "lr": ("medium", "an empirical likelihood (Thomas-Grunkemeier)"),
            "bootstrap": ("high", "resample the units"),
            "bca": ("medium", "the case bootstrap with a jackknife"),
            "parametric_bootstrap": None,
        }[kind]
    # semi-parametric
    if kind == "lr":
        if function == "param_cb":
            return "medium", "the partial likelihood profiled"
        return "low", "a profile over the baseline as well"
    return {
        "wald": ("high", "a sandwich or information variance"),
        "bootstrap": ("high", "resample the units"),
        "bca": ("medium", "the case bootstrap with a jackknife"),
        "parametric_bootstrap": None,
    }[kind]


def _iter_cells(data):
    for case in data["cases"]:
        for row in case["rows"]:
            for kind, cell in row["cells"].items():
                yield case, row, kind, cell


def _label(row):
    fn = row["function"]
    if row["target"] is not None and row["target"] not in ("qf",):
        if fn in ("cb", "band"):
            return f"{fn}(on={row['target']!r})"
    return fn


def _lists(data):
    reasons = data["reasons"]
    gaps: dict[tuple, dict] = {}
    lacking: dict[tuple, dict] = {}
    unreferenced: dict[tuple, dict] = {}
    unexplained = []
    slow = []
    disagreements = []
    for case, row, kind, cell in _iter_cells(data):
        cls = case["model_class"]
        names = {cls} | {_short(f) for f in case["fitters"]}
        label = _label(row)
        state = cell["state"]
        if state == UNEXPLAINED or state == "slow":
            item = {
                "case": case["case"],
                "function": label,
                "kind": kind,
                "what": cell.get("sub", ""),
                "call": cell.get("call", ""),
            }
            if "detail" in cell:
                item["detail"] = reasons[cell["detail"]]
            (slow if state == "slow" else unexplained).append(item)
        reason = reasons[cell["reason"]] if "reason" in cell else ""
        judged = None
        if state == REFUSED and kind in KINDS:
            judged = feasibility(cls, names, row["function"], kind)
            if (
                judged is not None
                and cell.get("sub") == "by design"
                and INFEASIBLE.search(reason)
            ):
                # the refusal's own reason is why the kind cannot be had
                judged = None
        if judged is not None:
            level, why = judged
            if cell.get("sub") == "by design":
                level = LEVELS[min(LEVELS.index(level) + 1, 2)]
            key = (cls, kind, level, cell.get("sub"))
            gap = gaps.setdefault(
                key,
                {
                    "level": level,
                    "model_class": cls,
                    "kind": kind,
                    "why_feasible": why,
                    "refusal": cell.get("sub"),
                    "functions": [],
                    "reasons": [],
                    "cases": [],
                },
            )
            for field, value in (
                ("functions", label),
                ("cases", case["case"]),
                ("reasons", reason if cell.get("sub") == "by design" else ""),
            ):
                if value and value not in gap[field]:
                    gap[field].append(value)
        if state in (REFUSED, NOT_FEASIBLE) and cell.get("detail") is not None:
            key = (cls, row["function"], kind, reasons[cell["detail"]])
            item = lacking.setdefault(
                key,
                {
                    "model_class": cls,
                    "function": row["function"],
                    "kind": kind,
                    "problem": reasons[cell["detail"]],
                    "cases": [],
                },
            )
            if case["case"] not in item["cases"]:
                item["cases"].append(case["case"])
        if (
            state == OFFERED
            and cell.get("evidence") == "no independent reference found"
        ):
            key = (cls, label, kind)
            item = unreferenced.setdefault(
                key,
                {
                    "model_class": cls,
                    "function": label,
                    "kind": kind,
                    "cases": [],
                },
            )
            if case["case"] not in item["cases"]:
                item["cases"].append(case["case"])
    for case in data["cases"]:
        for row in case["rows"]:
            if not row["takes_method"]:
                continue
            declared = set(row["declared"])
            for kind in KINDS:
                cell = row["cells"].get(kind)
                if cell is None:
                    continue
                offered = cell["state"] == OFFERED
                if kind in declared and cell["state"] not in (OFFERED, "slow"):
                    what = cell["state"]
                    if cell.get("sub"):
                        what += f" ({cell['sub']})"
                    if "reason" in cell:
                        what += ": " + data["reasons"][cell["reason"]]
                    disagreements.append(
                        {
                            "case": case["case"],
                            "function": _label(row),
                            "kind": kind,
                            "declared": "offered",
                            "observed": what,
                        }
                    )
                elif offered and kind not in set(
                    row.get("declared_any", declared)
                ):
                    disagreements.append(
                        {
                            "case": case["case"],
                            "function": _label(row),
                            "kind": kind,
                            "declared": "not offered",
                            "observed": "offered",
                        }
                    )
            if row.get("unknown_method"):
                unexplained.append(
                    {
                        "case": case["case"],
                        "function": _label(row),
                        "kind": UNKNOWN,
                        "what": row["unknown_method"],
                        "call": f"model.{row['function']}(..., "
                        f"method={UNKNOWN!r})",
                    }
                )
    ranked = sorted(
        gaps.values(),
        key=lambda g: (
            LEVELS.index(g["level"]),
            KIND_VALUE[g["kind"]],
            -len(g["cases"]) * len(g["functions"]),
            g["model_class"],
        ),
    )
    return {
        "gaps": ranked,
        "refusals_lacking": sorted(
            lacking.values(),
            key=lambda i: (i["model_class"], i["function"], i["kind"]),
        ),
        "offered_without_reference": sorted(
            unreferenced.values(),
            key=lambda i: (i["model_class"], i["function"], i["kind"]),
        ),
        "unexplained": unexplained,
        "slow": slow,
        "disagreements": disagreements,
    }


# ---------------------------------------------------------------------------
# The survey's view: one row a model class, one column a bound type
# ---------------------------------------------------------------------------
SURVEY_COLUMNS = OrderedDict(
    [
        ("exact", ("exact",)),
        ("wald", ("wald",)),
        ("lr", ("lr",)),
        ("bootstrap", ("bootstrap",)),
        ("band", ()),
        ("credible", ("credible",)),
        ("bca", ("bca",)),
        ("parametric_bootstrap", ("parametric_bootstrap",)),
    ]
)


def _by_design(cell, column):
    """Whether the survey counts a cell as refused by design: a reason
    of the method's own, a decision that closes it, or (the survey's
    reading of the exact column) the generic "no closed-form (exact)
    interval is built for it", most models having none to build."""
    if cell["state"] == NOT_FEASIBLE:
        return True
    if cell["state"] != REFUSED:
        return False
    return cell.get("sub") == "by design" or column == "exact"


def survey_view(data):
    """The matrix in the Bounds Survey's shape: a row a model class, a
    column a bound type, each cell ``all`` (offered by every bound
    function of every case), ``some`` (offered by some; ``missing`` lists
    the rest), ``design`` (offered where it is, refused by design or not
    feasible elsewhere), ``none`` (offered by none, and not built, or
    unexplained), ``refused`` (refused by design everywhere) or ``n/a``.
    ``bca`` and ``parametric_bootstrap`` are columns the survey does not
    have; ``pivotal`` and ``jeffreys`` are a row's ``also_offers``, as the
    survey shows them. A cell still running at the time limit is left
    out of its column's status and listed under ``slow``."""
    by_class: OrderedDict[str, list] = OrderedDict()
    for case in sorted(
        data["cases"],
        key=lambda c: (FAMILIES.index(c["family"]), c["model_class"]),
    ):
        by_class.setdefault(case["model_class"], []).append(case)
    rows = []
    for cls, cases in by_class.items():
        functions = sorted(
            {row["function"] for case in cases for row in case["rows"]}
        )
        cells = {}
        for column, kinds in SURVEY_COLUMNS.items():
            good, design, bad = 0, 0, 0
            missing: dict[str, list] = {}
            slow: dict[str, list] = {}
            for case in cases:
                for row in case["rows"]:
                    if column == "band":
                        if row["function"] != "band":
                            continue
                        states = [c["state"] for c in row["cells"].values()]
                        state = OFFERED if OFFERED in states else "none"
                        found = [{"state": state}]
                    else:
                        if row["function"] == "band":
                            continue
                        found = [
                            row["cells"][k]
                            for k in kinds
                            if k in row["cells"]
                            and row["cells"][k]["state"] != NOT_APPLICABLE
                        ]
                    if not found:
                        continue
                    if all(c["state"] == "slow" for c in found):
                        slow.setdefault(_label(row), []).append(case["case"])
                        continue
                    if any(c["state"] == OFFERED for c in found):
                        good += 1
                        continue
                    if all(_by_design(c, column) for c in found):
                        design += 1
                    else:
                        bad += 1
                    missing.setdefault(_label(row), []).append(case["case"])
            if not good + design + bad:
                status = "n/a"
            elif good and not design and not bad:
                status = "all"
            elif good and not bad:
                status = "design"
            elif good:
                status = "some"
            elif not bad:
                status = "refused"
            else:
                status = "none"
            cell: dict[str, Any] = {"status": status}
            if missing and status != "refused":
                n = len(cases)
                cell["missing"] = [
                    (
                        fn
                        if len(set(names)) == n
                        else f"{fn} [{', '.join(sorted(set(names)))}]"
                    )
                    for fn, names in sorted(missing.items())
                ]
            if slow:
                cell["slow"] = [
                    f"{fn} [{', '.join(sorted(set(names)))}]"
                    for fn, names in sorted(slow.items())
                ]
            cells[column] = cell
        also = sorted(
            {
                kind
                for case in cases
                for row in case["rows"]
                for kind, c in row["cells"].items()
                if kind in ("pivotal", "jeffreys") and c["state"] == OFFERED
            }
        )
        rows.append(
            {
                "model": cls,
                "family": cases[0]["family"],
                "cases": len(cases),
                "bound_methods": functions,
                "cells": cells,
                "also_offers": also,
            }
        )
    return {"columns": list(SURVEY_COLUMNS), "rows": rows}


def _totals(data):
    totals: dict[str, Counter] = defaultdict(Counter)
    for _case, _row, kind, cell in _iter_cells(data):
        state = cell["state"]
        if state == REFUSED:
            state = f"refused ({cell.get('sub')})"
        if state == OFFERED:
            state = f"offered ({cell.get('evidence')})"
        totals[GROUP_OF.get(kind, "other")][state] += 1
        totals["all"][state] += 1
    return {g: dict(sorted(c.items())) for g, c in sorted(totals.items())}


# ---------------------------------------------------------------------------
# render: the page, from the JSON alone
# ---------------------------------------------------------------------------
COLUMN_ORDER = (
    "wald",
    "lr",
    "exact",
    "pivotal",
    "bootstrap",
    "parametric_bootstrap",
    "bca",
    "credible",
    "jeffreys",
    "hall-wellner",
    "nair",
    "default",
)
HEADER = {
    "wald": "Wald",
    "lr": "LR",
    "exact": "exact",
    "pivotal": "pivotal",
    "bootstrap": "boot",
    "parametric_bootstrap": "p-boot",
    "bca": "BCa",
    "credible": "credible",
    "jeffreys": "Jeffreys",
    "hall-wellner": "H-W band",
    "nair": "Nair band",
    "default": "(no method=)",
}
SYMBOLS = (
    ("●", "offered by every case and target"),
    ("◐", "offered by some cases or targets, not others"),
    ("○", "refused by design: a ValueError with a reason of its own"),
    ("◌", "refused as not built: check_bound_method's generic reason"),
    ("⊘", "not feasible: refused, and a decision in DECISIONS.md closes it"),
    (
        "?",
        "unexplained: another exception, no finite number, or method= "
        "ignored (see the list below)",
    ),
    ("⧗", "still running at the time limit"),
    (
        "r",
        "(after a symbol) a test checks it against an independent "
        "reference",
    ),
    ("c", "(after a symbol) a calibration study measures its coverage"),
    ("·", "not a kind this function takes"),
)


def _rst(text):
    return " ".join(_escape(text).split())


def _escape(text):
    text = str(text).replace("\\", "\\\\")
    for char in "*`|":
        text = text.replace(char, "\\" + char)
    text = re.sub(r"(\w)_(?=\W|$)", r"\1\\_", text)
    return text


def _literal(text):
    text = " ".join(str(text).split())
    return f"``{text}``" if "``" not in text else _rst(text)


def _symbol(cells):
    cells = [c for c in cells if c["state"] != NOT_APPLICABLE]
    if not cells:
        return "·"
    states = [c["state"] for c in cells]
    offered = states.count(OFFERED)
    if offered == len(states):
        base = "●"
    elif offered:
        base = "◐"
    elif NOT_FEASIBLE in states:
        base = "⊘"
    elif any(
        c["state"] == REFUSED and c.get("sub") == "not built" for c in cells
    ):
        base = "◌"
    elif REFUSED in states:
        base = "○"
    elif "slow" in states and UNEXPLAINED not in states:
        return "⧗"
    else:
        return "?"
    evidence = {c.get("evidence") for c in cells}
    if "reference-tested" in evidence:
        base += "r"
    elif "coverage study" in evidence:
        base += "c"
    if UNEXPLAINED in states:
        base += "?"
    if "slow" in states:
        base += "⧗"
    return base


def _cases_text(cases, limit=6):
    shown = ", ".join(cases[:limit])
    if len(cases) > limit:
        shown += f" (+{len(cases) - limit} more)"
    return shown


def render(data):
    out = []
    add = out.append
    title = "Bounds Matrix"
    add(".. This page is written by scripts/bounds_matrix.py from")
    add("   docs/_data/bounds_matrix.json; do not edit it by hand.")
    add("")
    add(title)
    add("=" * len(title))
    add("")
    add(
        f"Generated from ``dev`` at commit ``{data['commit'][:12]}`` on "
        f"{data['date']} by ``scripts/bounds_matrix.py`` (the data: "
        "``docs/_data/bounds_matrix.json``)."
    )
    add("")
    add(
        "Every model of the conformance registry, every bound function it "
        "declares and every kind of bound, as the code answered when each "
        "was called on the registry's own fit of the model: the default "
        "level, two-sided, "
        f"{data['settings']['query']}, the bootstraps at "
        f"{data['settings']['n_boot']} replicates (seeded), and a limit of "
        f"{data['settings']['timeout_seconds']:g} s a call. "
        "The design rule is "
        "the one in :doc:`Design Principles` and ``CLAUDE.md`` (every "
        "bound): a model aims to offer every kind of bound, and a kind it "
        "lacks is refused with a ``ValueError`` that says why and what to "
        "use instead. Where the registry's declarations "
        "(``registry_bound_methods.py`` and each case's swept bounds) and "
        "the calls disagree, the calls are what is shown, and the "
        "disagreement is listed."
    )
    add("")
    add("Legend")
    add("------")
    add("")
    add(".. list-table::")
    add("   :header-rows: 1")
    add("   :widths: 10 90")
    add("")
    add("   * - Symbol")
    add("     - Meaning")
    for symbol, meaning in SYMBOLS:
        add(f"   * - {symbol}")
        add(f"     - {_rst(meaning)}")
    add("")
    add(
        "The kinds are grouped as the six of the bounds work: **Wald** "
        "(``wald``; the non-parametric estimates' transforms, "
        "``bound_type=`` and ``variance=``, are Wald bounds and are listed "
        "with each row), **likelihood ratio** (``lr``; an empirical "
        "likelihood for a non-parametric estimate), **exact** (``exact``, "
        "and ``pivotal``, a pivot's exact distribution), **bootstrap** "
        "(``bootstrap``, the case bootstrap, and ``parametric_bootstrap``), "
        "**BCa** (``bca``) and **Bayesian credible** (a Bayesian fit's "
        "``*_cri``, and the Jeffreys interval, the equal-tailed interval "
        "of the posterior under the Jeffreys prior). The simultaneous "
        "bands' ``hall-wellner`` and ``nair`` are columns of their own, as "
        "the survey's band column."
    )
    add("")
    add("Totals")
    add("------")
    add("")
    add("Cells, one per case, bound function and target, and kind:")
    add("")
    totals = data["totals"]
    states = sorted({s for g in totals.values() for s in g})
    groups = [g for g in [*GROUPS, "other"] if g in totals] + ["all"]
    add(".. list-table::")
    add("   :header-rows: 1")
    add("")
    add("   * - State")
    for g in groups:
        add(f"     - {g}")
    for state in states:
        add(f"   * - {_rst(state)}")
        for g in groups:
            add(f"     - {totals.get(g, {}).get(state, 0)}")
    add("")
    lists = data["lists"]
    add(
        f"Gaps: {len(lists['gaps'])}; refusals that do not name the "
        f"argument, the reason or an alternative: "
        f"{len(lists['refusals_lacking'])}; offered with no independent "
        f"reference found: {len(lists['offered_without_reference'])}; "
        f"unexplained cells: {len(lists['unexplained'])}; still running at "
        f"the limit: {len(lists['slow'])}; disagreements with the "
        f"registry: {len(lists['disagreements'])}."
    )
    add("")
    _render_tables(data, add)
    _render_lists(data, add)
    return "\n".join(out).rstrip() + "\n"


def _table_rows(data):
    """family -> (model class, function) -> {symbols: [cases]}: each
    case's symbols, one a column, over the function's targets; cases of a
    class whose symbols agree share a row."""
    by_family: OrderedDict[str, OrderedDict] = OrderedDict(
        (f, OrderedDict()) for f in data["families"]
    )
    for case in data["cases"]:
        fam = by_family.setdefault(case["family"], OrderedDict())
        own: OrderedDict[str, dict] = OrderedDict()
        for row in case["rows"]:
            item = own.setdefault(
                row["function"], {"cells": defaultdict(list), "targets": []}
            )
            if row["target"] is not None and row["target"] not in (
                item["targets"]
            ):
                item["targets"].append(row["target"])
            for kind, cell in row["cells"].items():
                item["cells"][kind].append(cell)
        if not case["rows"]:
            label = "(no bound function)"
            if case.get("fit"):
                label = "(the fit failed)"
            own[label] = {"cells": {}, "targets": []}
        for fn, item in own.items():
            symbols = tuple(
                (k, _symbol(item["cells"][k]))
                for k in COLUMN_ORDER
                if k in item["cells"]
            )
            key = (case["model_class"], fn)
            groups = fam.setdefault(key, OrderedDict())
            group = groups.setdefault((symbols, tuple(item["targets"])), [])
            group.append(case["case"])
    return by_family


def _render_tables(data, add):
    add("The matrix")
    add("----------")
    add("")
    add(
        "A row is a model class, one of its bound functions (with its "
        "targets, ``on=``) and the registry cases of that class for which "
        "the function's cells read the same; cases that read differently "
        "get rows of their own."
    )
    add("")
    for family, items in _table_rows(data).items():
        if not items:
            continue
        add(family[0].upper() + family[1:])
        add("~" * len(family))
        add("")
        used = {
            k
            for groups in items.values()
            for (symbols, _t) in groups
            for k, _s in symbols
        }
        columns = [k for k in COLUMN_ORDER if k in used]
        add(".. list-table::")
        add("   :header-rows: 1")
        add("")
        add("   * - Model")
        add("     - Function")
        for column in columns:
            add(f"     - {HEADER[column]}")
        add("     - Cases")
        for (cls, fn), groups in sorted(items.items()):
            for (symbols, targets), cases in groups.items():
                found = dict(symbols)
                label = fn
                if targets and fn in ("cb", "band", "cb_at_usage"):
                    label += " (" + ", ".join(targets) + ")"
                add(f"   * - {cls}")
                add(f"     - {_rst(label)}")
                for column in columns:
                    add(f"     - {found.get(column, '·')}")
                add(f"     - {_rst(_cases_text(cases, 5))}")
        add("")


def _render_lists(data, add):
    lists = data["lists"]
    add("Gaps")
    add("----")
    add("")
    add(
        "A kind that a bound function refuses and that is feasible, ranked "
        "by how feasible (high, medium, low), then by kind (Wald, LR, "
        "bootstrap, BCa, parametric bootstrap, exact) and by the number of "
        "cases. Feasible means: Wald where there is a Hessian or a "
        "variance, LR where there is a likelihood to profile (an empirical "
        "likelihood for a non-parametric estimate, the partial likelihood "
        "for a Cox model's coefficients), the bootstraps where the units "
        "can be resampled or the fit simulated, exact where a pivot or "
        "closed form exists. A refusal by design moves a gap one level "
        "down: its reason may be why the kind is not feasible, and is "
        "quoted. A Bayesian fit, a tree and a simultaneous band have no "
        "gaps in the frequentist kinds."
    )
    add("")
    if not lists["gaps"]:
        add("None.")
        add("")
    for gap in lists["gaps"]:
        text = (
            f"**{gap['level']}**: {gap['model_class']}, "
            f"``method='{gap['kind']}'`` on "
            f"{', '.join(gap['functions'])}: {gap['why_feasible']}. "
            f"Refused ({gap['refusal']}"
        )
        if gap["reasons"]:
            text += ": " + "; ".join(r[:160] for r in gap["reasons"][:2])
        text += f"). Cases: {_cases_text(gap['cases'])}."
        add("- " + _rst_keep(text))
    add("")
    add("Refusals that leave something out")
    add("---------------------------------")
    add("")
    add(
        "A refusal names the argument (``method=``), says why the bound is "
        "not there and names what to use instead (principles 2 and 22; "
        "the check is the conformance suite's own, "
        "``test_options._refusal_problem``)."
    )
    add("")
    if not lists["refusals_lacking"]:
        add("None.")
        add("")
    for item in lists["refusals_lacking"]:
        add(
            f"- {item['model_class']}.{item['function']}, "
            f"``method='{item['kind']}'``: {_rst(item['problem'])} "
            f"Cases: {_rst(_cases_text(item['cases']))}."
        )
    add("")
    add("Offered, with no independent reference found")
    add("---------------------------------------------")
    add("")
    add(
        "An offered kind with no test outside the conformance suite that "
        "calls the function with that kind, names the model and marks an "
        "independent reference (R, lifelines, mpmath, a closed form, a "
        "published value, ...), and no calibration study that does. Read "
        "from the tests' source, not run: a lead, not a verdict."
    )
    add("")
    groups: OrderedDict[str, list] = OrderedDict()
    for item in lists["offered_without_reference"]:
        groups.setdefault(item["model_class"], []).append(item)
    for cls, items in groups.items():
        parts = [
            f"{i['function']} ``{i['kind']}`` ({len(i['cases'])})"
            for i in items
        ]
        add(f"- {cls}: " + _rst_keep("; ".join(parts)) + ".")
    if not groups:
        add("None.")
    add("")
    add("Unexplained cells")
    add("-----------------")
    add("")
    add(
        "A call that raised something other than a ``ValueError``, returned "
        "no finite number, returned the default method's bounds for another "
        "kind (``method=`` ignored, checked at two other levels and at every "
        "time of the query), or returned a bound for a value that is no kind "
        "of bound. The call is on the case's own fit, at the point given "
        "above; a bootstrap's NaN at 5 replicates may be the small count "
        "(fewer than two usable refits). Grouped by what happened."
    )
    add("")
    groups = OrderedDict(
        [
            ("Raised another exception", []),
            ("NaN with no warning (silent)", []),
            ("NaN with a warning saying why", []),
            ("method= ignored or not checked", []),
            ("Other", []),
        ]
    )
    for item in lists["unexplained"]:
        what = item["what"]
        if what.startswith("raised"):
            groups["Raised another exception"].append(item)
        elif "no warning" in what:
            groups["NaN with no warning (silent)"].append(item)
        elif "with a warning" in what:
            groups["NaN with a warning saying why"].append(item)
        elif "default" in what or item["kind"] == UNKNOWN:
            groups["method= ignored or not checked"].append(item)
        else:
            groups["Other"].append(item)
    if not lists["unexplained"]:
        add("None.")
        add("")
    for title, items in groups.items():
        if not items:
            continue
        add(f"**{title}** ({len(items)})")
        add("")
        for item in items:
            text = (
                f"- {_rst(item['case'])}: {_literal(item['call'])}: "
                f"{_rst(item['what'])}"
            )
            if item.get("detail"):
                text += f" ({_rst(item['detail'][:200])})"
            add(text)
        add("")
    add("Still running at the limit")
    add("--------------------------")
    add("")
    if not lists["slow"]:
        add("None.")
    for item in lists["slow"]:
        add(f"- {item['case']}: {_literal(item['call'])}")
    add("")
    add("Disagreements with the registry")
    add("-------------------------------")
    add("")
    add(
        "Where ``registry_bound_methods.py`` and the cases' swept bounds "
        "declare a kind offered and the call did not offer it, or the call "
        "offered a kind they do not declare. A kind declared offered that "
        "was still running at the limit is listed above, not here."
    )
    add("")
    if not lists["disagreements"]:
        add("None.")
    for item in lists["disagreements"]:
        add(
            f"- {item['case']}: {_rst(item['function'])} "
            f"``method='{item['kind']}'``: declared {item['declared']}, "
            f"{_rst(item['observed'])}."
        )
    add("")


def _rst_keep(text):
    """Escape the parts of ``text`` outside its inline literals."""
    pieces = re.split(r"(``[^`]+``|\*\*[^*]+\*\*)", text)
    return "".join(
        p if p.startswith(("``", "**")) else _escape(p) for p in pieces
    )


def check():
    data = json.loads(JSON_PATH.read_text())
    want = render(data)
    have = PAGE_PATH.read_text() if PAGE_PATH.exists() else ""
    if want != have:
        print(
            f"{PAGE_PATH.name} is not what "
            f"{JSON_PATH.relative_to(ROOT)} renders to; run "
            "python scripts/bounds_matrix.py render",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_worker":
        probe_case(argv[1], argv[2], float(argv[3]))
        return 0
    if argv and argv[0] == "_recheck":
        recheck_case(argv[1], argv[2], float(argv[3]), json.loads(argv[4]))
        return 0
    parser = argparse.ArgumentParser(
        description="The bounds coverage matrix (docs/Bounds Matrix.rst)."
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="fail when the committed page is not the JSON's rendering",
    )
    sub = parser.add_subparsers(dest="step")
    p = sub.add_parser("collect", help="call every bound (an hour or more)")
    p.add_argument("--cache", default=str(ROOT / "build" / "bounds_matrix"))
    p.add_argument("--jobs", type=int, default=1)
    p.add_argument("--timeout", type=float, default=TIMEOUT)
    p.add_argument("--only", default="", help="a regex of case names")
    r = sub.add_parser(
        "recheck",
        help="call again, at two other levels, the kinds whose "
        "bounds equalled the default's",
    )
    r.add_argument("--cache", default=str(ROOT / "build" / "bounds_matrix"))
    r.add_argument("--timeout", type=float, default=TIMEOUT)
    b = sub.add_parser("build", help="classify the calls; write the JSON")
    b.add_argument("--cache", default=str(ROOT / "build" / "bounds_matrix"))
    b.add_argument("--timeout", type=float, default=TIMEOUT)
    b.add_argument("--commit", default="", help="the dev commit called")
    b.add_argument("--date", default="", help="the date of the calls")
    sub.add_parser("render", help="write the page from the JSON")
    args = parser.parse_args(argv)
    if args.check:
        return check()
    if args.step == "collect":
        collect(args)
    elif args.step == "recheck":
        recheck(args)
    elif args.step == "build":
        build(args)
        PAGE_PATH.write_text(render(json.loads(JSON_PATH.read_text())))
    elif args.step == "render":
        PAGE_PATH.write_text(render(json.loads(JSON_PATH.read_text())))
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

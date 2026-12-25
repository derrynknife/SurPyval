#!/usr/bin/env python3
"""The bounds coverage matrix of the documentation
(``docs/Bounds Matrix.rst``): every model of the conformance registry,
every bound method its fit has, every kind of bound, as the code answers
today.

The steps, each repeatable and each resuming where it stopped (the
results go to one JSON-lines file a case under ``--cache``, written call
by call):

``collect``
    calls every (case, declared bound function, kind) of the conformance
    registry (``surpyval/tests/conformance/registry.py``) on the case's
    own fit and records what each call did: returned a bound (finite or
    not), refused it with a ``ValueError`` (and its message), raised
    something else, or was still running at the time limit. One
    subprocess a case (``--jobs`` at a time), a time limit a call
    (``--timeout``, 60 s; a call that does not answer to the alarm is
    killed and recorded as still running), the bootstraps at 5 replicates
    and seeded, a function at the middle time of the case's query, every
    parameter of a ``param_cb``, the default ``alpha_ci``, two-sided. An
    hour or more for the registry; ``--case NAME`` collects one case
    again from the start.
``extras``
    the same for every public bound method of each fit that the registry
    does not declare (found by name: ``*_cb``, ``*_cri``, ``cb``,
    ``band``, ``rmst``, ``rmtl``, ``cri``), called with arguments made
    from its signature; what it cannot call is recorded with the reason.
``recheck``
    calls again, at two other levels, a kind whose bounds equalled the
    default call's (``method=`` ignored, or a coincidence of the level).
``recall``
    calls again, at the registry's ``n_boot`` (200 where it sets none), a
    bootstrap that gave no finite number at 5 replicates.
``retime``
    calls each call still running at the limit again, alone, up to
    ``--cap`` seconds (300), recording how long it took. Run it with the
    machine to itself.
``build``
    joins the calls with what the registry declares
    (``registry_bound_methods.py`` and each case's swept ``Bound``\\ s),
    the evidence recorded by hand (:data:`REFERENCE_TESTS`,
    :data:`COVERAGE_STUDIES` and the plain families' study's own
    declarations) and the decisions of ``DECISIONS.md`` that close a bound
    (:data:`CLOSED_BY_DECISION`), classifies every cell, and writes
    ``docs/_data/bounds_matrix.json`` and the page. ``--commit`` names the
    ``dev`` commit the data are given as of (on a branch, ``HEAD`` is not
    ``dev``'s). The commits the calls were made on are recorded with them
    (:func:`_emit`), as a cache can hold calls of several.
``annotate``
    marks every offered cell of the committed JSON with whether a user can
    check its coverage on their own fit (``coverage_check``; ``"check"``
    and ``"check_reason"``: the model class has no check yet, its design
    is refused by ``_coverage_check.refusal``, or the bound function is
    not one it takes), fitting only the fixtures of the classes that
    have it, and renders. ``build`` does the same. The page then lists
    it ("What a user can check") and the survey's view gives each row's
    count.
    ``--into`` puts the cases of the cache into the committed JSON and
    leaves the others as they are: for a new case, or a few whose cells
    changed.
``render``
    writes ``docs/Bounds Matrix.rst`` from the JSON alone (the lists, the
    totals and the survey's view are derived here). ``--check`` renders
    it in memory and fails when the committed page differs:
    ``surpyval/tests/test_bounds_matrix.py`` runs it. ``survey`` prints
    the survey's view (a row a model class, a column a bound type).

    python scripts/bounds_matrix.py collect --cache build/bm --jobs 2
    python scripts/bounds_matrix.py extras --cache build/bm
    python scripts/bounds_matrix.py recheck --cache build/bm
    python scripts/bounds_matrix.py recall --cache build/bm
    python scripts/bounds_matrix.py retime --cache build/bm
    python scripts/bounds_matrix.py build --cache build/bm --commit SHA
    python scripts/bounds_matrix.py --check

Each cell is one of OFFERED (the call returned a bound), REFUSED (a
``ValueError`` saying why: by design, or not built where its words say
so), NOT FEASIBLE (refused, and a decision in ``DECISIONS.md`` closes it),
DOCUMENTED (every number nan, with a warning that a :data:`DOCUMENTED_NAN`
entry matches: undefined on this fit, as the package documents; counted
with the refusals by design) or UNEXPLAINED (anything else: another
exception, no finite number, ``method=`` ignored), or still running at the
limit. The page lists the
gaps and the disagreements with the registry's declarations.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
# The package beside the script, not an installed one: an editable install
# of another checkout would otherwise answer every call (its cache then
# records this checkout's commit for that other code).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def _check_package() -> None:
    """Refuse to run on a ``surpyval`` that is not the one beside the
    script."""
    import surpyval

    found = Path(surpyval.__file__).resolve().parent
    if found != (ROOT / "surpyval").resolve():
        raise SystemExit(
            f"scripts/bounds_matrix.py imported surpyval from {found}, not "
            f"from the checkout it belongs to ({ROOT / 'surpyval'}): its "
            "calls would be of other code, recorded as this checkout's "
            f"commit. Run it with PYTHONPATH={ROOT}, or from a checkout "
            "whose own package is the one installed."
        )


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
#: How much of a warning a call keeps ("Category: message"): enough that a
#: DOCUMENTED_NAN pattern is matched on the whole warning, not on a cut
#: one (a joint function's warning quotes every point of the query). The
#: page shows less.
WARNING_KEEP = 2000

#: The states of a cell.
OFFERED, REFUSED, NOT_FEASIBLE, UNEXPLAINED = (
    "offered",
    "refused",
    "not feasible",
    "unexplained",
)
#: A call whose every number is nan, with a warning that a
#: :data:`DOCUMENTED_NAN` entry matches: the bound does not exist on this
#: fit, as the package documents (counted with the refusals by design).
DOCUMENTED = "undefined on this fit: documented"
#: A param_cb of a parameter held fixed (a binomial's n), or of a
#: coefficient the fit aliased (listed in ``model.aliased``): no bound to
#: give, whatever the kind.
NOT_APPLICABLE = "n/a"
#: The start of the warning a regression's bound gives on a coefficient
#: the fit aliased (``_aliasing.warn_not_estimated``), the coefficient
#: named: every number is nan, by every kind (#1936).
ALIASED_WARNING = (
    "UserWarning: The coefficient {!r} was not estimated: its covariate "
    "column is aliased"
)


# ---------------------------------------------------------------------------
# collect: the worker, in a subprocess of its own a case
# ---------------------------------------------------------------------------
@lru_cache(maxsize=1)
def _code():
    """The commit checked out, marked where the package has changes that
    are not committed; "" where git cannot say."""
    commit = _git("rev-parse", "HEAD")
    changed = commit and _git("status", "--porcelain", "--", "surpyval")
    return commit + (" with uncommitted changes" if changed else "")


#: The records of a call made, which :func:`_emit` marks with its code.
CALLS = ("call", "recheck", "recall", "retime")


def _emit(handle, record):
    if record["type"] in CALLS and _code():
        record = {**record, "commit": _code()}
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
    if spec.kind == "extra":
        out = method(*spec.query[0], **kw)
        if isinstance(out, dict) and "lower" in out:
            return (out["lower"], out["upper"])
        if hasattr(out, "select_dtypes"):  # a table of bounds
            return out.select_dtypes("number").to_numpy(dtype=float)
        return out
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


#: What a bound method is, by name: the methods ``extras`` looks for on
#: every fitted model, beside those the registry declares.
BOUND_NAME = re.compile(r"(_cb|_cri)$|^(cb|cri|band|rmst|rmtl)$")


class _ExtraSpec:
    """A stand-in for a registry ``Bound`` of a method the case does not
    declare: called with arguments made from its signature."""

    kind = "extra"
    on = ()
    per_cause = False
    nan_ok = False
    level = "alpha_ci"

    def __init__(self, method, args):
        self.method = method
        self.query = (tuple(args),)
        self.kwargs = {}
        self.name = method


def _extra_args(case, model, method):
    """The positional arguments of an undeclared bound method, made from
    its signature and the case's query, or a reason it cannot be
    called."""
    import inspect

    import numpy as np

    from surpyval.tests.conformance import test_options as T

    params = inspect.signature(method).parameters
    x = np.asarray(case.x)
    mid = x[len(x) // 2] if len(x) else None
    args = []
    for name, p in params.items():
        if p.kind not in (p.POSITIONAL_ONLY, p.POSITIONAL_OR_KEYWORD):
            continue
        if p.default is not p.empty:
            break
        if name == "s":
            # (a landmark: the first of the query, inside the landmarks)
            args.append(x[0])
        elif name in ("x", "t", "times", "tau", "age", "x_new", "given"):
            args.append(mid)
        elif name in ("p", "q", "prob", "probability"):
            args.append(0.5)
        elif name in ("name", "param", "parameter"):
            try:
                names = T._parameters(model)[0]
            except Exception:  # noqa: BLE001 - reason recorded
                names = list(getattr(model, "parameter_names", []))
            if not names:
                return None, "no parameter to name"
            args.append(names[0])
        elif name in ("Z", "z", "covariates", "row"):
            if case.Z is None:
                return None, f"needs {name!r} and the case has none"
            args.append(np.asarray(case.Z)[len(x) // 2 if len(x) else 0])
        elif name in ("event", "cause", "e", "state", "to_state", "k"):
            if not case.events:
                return None, f"needs {name!r} and the case has no causes"
            args.append(case.events[0])
        elif name in ("fn", "func", "function"):
            args.append(lambda m: float(np.ravel(m.params)[0]))
        else:
            return None, f"needs the argument {name!r}, which is not made"
    return args, None


def extra_rows(case, model, declared):
    """The public bound methods of ``model`` that ``case`` does not
    declare: (rows to call, {name: why not called})."""
    import inspect
    import warnings

    rows, not_called = [], {}
    for name in sorted(dir(model)):
        if name.startswith("_") or name in declared:
            continue
        if not BOUND_NAME.search(name):
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                method = getattr(model, name)
            except Exception as error:  # noqa: BLE001 - recorded
                not_called[name] = f"reading it raised {type(error).__name__}"
                continue
        if not callable(method):
            continue
        try:
            params = inspect.signature(method).parameters
        except (TypeError, ValueError):
            not_called[name] = "no signature to call it by"
            continue
        args, why = _extra_args(case, model, method)
        if args is None:
            not_called[name] = why
            continue
        takes = "method" in params
        default = (params["method"].default or "wald") if takes else None
        rows.append(
            {
                "function": name,
                "target": None,
                "event": None,
                "spec": _ExtraSpec(name, args),
                "by_kind": {},
                "parts": [""],
                "takes_method": takes,
                "default": default,
                "swept": [],
                "variants": [],
                "params": list(params),
                "kind_of_bound": "extra",
            }
        )
    return rows, not_called


def extras_case(name, out_path, timeout):
    """Call every undeclared bound method of case ``name``, appending to
    ``out_path`` (the case's cache file)."""
    import warnings

    import numpy as np

    from surpyval.tests.conformance.registry import CASE_BY_NAME
    from surpyval.tests.conformance.registry_bound_methods import also_offered

    case = CASE_BY_NAME[name]
    done, stalled = set(), set()
    if os.path.exists(out_path):
        with open(out_path) as handle:
            for line in handle:
                record = json.loads(line)
                if record["type"] == "call":
                    done.add(record["key"])
                if record["type"] == "extras_done":
                    return
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
    declared = {spec.method for spec in case.bounds}
    rows, not_called = extra_rows(case, model, declared)
    with open(out_path, "a") as handle:
        if "extras" not in done:
            _emit(
                handle,
                {
                    "type": "call",
                    "key": "extras",
                    "status": "returned",
                    "not_called": not_called,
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
                            "nan_ok": False,
                            "label": row["function"],
                            "args": _jsonable(list(row["spec"].query[0])),
                        }
                        for row in rows
                    ],
                },
            )
        _probe_rows(handle, case, model, rows, done, stalled, timeout)
        _emit(handle, {"type": "extras_done"})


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


def _kept_warnings(caught):
    """The warnings a call records: the first three distinct ones, each
    as "Category: message" cut at :data:`WARNING_KEEP` characters."""
    kept: list[str] = []
    for w in caught:
        text = f"{w.category.__name__}: {w.message}"[:WARNING_KEEP]
        if text not in kept:
            kept.append(text)
    return kept[:3]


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
            record["warnings"] = _kept_warnings(caught)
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
    rows = _all_rows(case, model)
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


def _all_rows(case, model):
    """The declared rows and the undeclared bound methods' rows, by
    (function, target)."""
    rows = _rows(case, model)
    declared = {spec.method for spec in case.bounds}
    rows += extra_rows(case, model, declared)[0]
    return {(r["function"], str(r["target"])): r for r in rows}


def _registry_n_boot(case, function, kind):
    """The ``n_boot`` the registry's sweep of ``kind`` on ``function``
    uses, or 200 (the package's default)."""
    for spec in case.bounds:
        if spec.method == function and spec.kwargs.get("method") == kind:
            if "n_boot" in spec.kwargs:
                return int(spec.kwargs["n_boot"])
    return 200


def recall_case(name, out_path, timeout, keys):
    """Call again, at the registry's ``n_boot`` (200 where it sets none),
    the resampled kinds that gave no finite number at 5 replicates."""
    import warnings

    import numpy as np

    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME[name]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
    rows = _all_rows(case, model)
    with open(out_path, "a") as handle:
        for key in keys:
            fn, target, kind, part = key.split("|")
            n_boot = _registry_n_boot(case, fn, kind)
            record = _probe_one(
                case,
                model,
                rows[(fn, target)],
                kind,
                part,
                timeout,
                extra={"n_boot": n_boot, "random_state": 0},
            )
            _emit(
                handle,
                {"type": "recall", "key": key, "n_boot": n_boot}
                | {"record": record},
            )


def retime_one(name, out_path, cap, key):
    """Call one cell alone with a limit of ``cap`` seconds and record how
    long it took."""
    import warnings

    import numpy as np

    from surpyval.tests.conformance.registry import CASE_BY_NAME

    case = CASE_BY_NAME[name]
    with warnings.catch_warnings(), np.errstate(all="ignore"):
        warnings.simplefilter("ignore")
        model = case.fit(case.data())
    rows = _all_rows(case, model)
    fn, target, kind, part = key.split("|")
    record = _probe_one(
        case,
        model,
        rows[(fn, target)],
        None if kind == "None" else kind,
        part,
        cap,
    )
    with open(out_path, "a") as handle:
        _emit(
            handle,
            {"type": "retime", "key": key, "cap": cap, "record": record},
        )


def _cases_with(cache, select):
    """{case: [keys]} of the cached calls ``select(call)`` picks."""
    out = {}
    for name, data in _load_cache(cache).items():
        keys = [
            key
            for key, call in data["calls"].items()
            if key.count("|") == 3 and select(call)
        ]
        if keys:
            out[name] = keys
    return out


def _run_cases(args, worker, todo, limit):
    """Run ``worker`` on each case's keys, one process at a time."""
    for name, keys in todo.items():
        print(f"  {name}: {len(keys)}", flush=True)
        try:
            subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    worker,
                    name,
                    str(Path(args.cache) / _file_name(name)),
                    str(limit),
                    json.dumps(keys),
                ],
                timeout=limit * len(keys) + 300,
                cwd=str(ROOT),
                check=False,
            )
        except subprocess.TimeoutExpired:
            print(f"  {name}: stopped at its limit", flush=True)


def recall(args):
    def nan_resample(call):
        result = call.get("result") or {}
        return (
            call.get("status") == "returned"
            and call.get("kind") in RESAMPLED
            and result.get("size")
            and not result.get("finite")
            and result.get("nan")
        )

    todo = {}
    for name, keys in _cases_with(args.cache, nan_resample).items():
        recalled = _load_cache(args.cache)[name]["recalls"]
        keys = [k for k in keys if k not in recalled]
        if keys:
            todo[name] = keys
    _run_cases(args, "_recall", todo, args.timeout)


def retime(args):
    """Each call still running at the limit, alone, up to ``--cap``
    seconds: one process at a time, the caller holding the machine."""

    def stalled(call):
        return call.get("status") in ("timeout", "killed")

    cache = _load_cache(args.cache)
    env = dict(os.environ, OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
    env["OPENBLAS_NUM_THREADS"] = "1"
    for name, keys in _cases_with(args.cache, stalled).items():
        if getattr(args, "case", None) and name not in args.case:
            continue
        timed = cache[name]["retimes"]
        for key in keys:
            if key in timed:
                continue
            path = Path(args.cache) / _file_name(name)
            started = time.time()
            try:
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "_retime",
                        name,
                        str(path),
                        str(args.cap),
                        key,
                    ],
                    timeout=args.cap + 120,
                    cwd=str(ROOT),
                    env=env,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                with open(path, "a") as handle:
                    _emit(
                        handle,
                        {
                            "type": "retime",
                            "key": key,
                            "cap": args.cap,
                            "record": {
                                "status": "killed",
                                "seconds": round(time.time() - started, 1),
                            },
                        },
                    )
            print(f"  {name} {key}: {time.time() - started:.0f} s", flush=True)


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


def _is_done(path, marker="done"):
    if not path.exists():
        return False
    with open(path) as handle:
        return any(json.loads(line)["type"] == marker for line in handle)


def _selected(args):
    from surpyval.tests.conformance.registry import CASES

    names = [c.name for c in CASES]
    if getattr(args, "case", None):
        missing = sorted(set(args.case) - set(names))
        if missing:
            raise SystemExit(f"no registry case named {missing}")
        return [n for n in names if n in args.case]
    return [n for n in names if not args.only or re.search(args.only, n)]


def collect(args, worker="_worker", marker="done"):
    cache = Path(args.cache)
    cache.mkdir(parents=True, exist_ok=True)
    names = _selected(args)
    if getattr(args, "case", None) and worker == "_worker":
        # a case collected again from the start (its model changed)
        for name in names:
            path = cache / _file_name(name)
            if path.exists():
                path.unlink()
    todo = [n for n in names if not _is_done(cache / _file_name(n), marker)]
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
                    worker,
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
                if not _is_done(path, marker):
                    # crashed (a segfault, an exit): record the call and go on
                    key = _finish_killed(path, None)
                    print(f"  {name}: worker ended in {key}", flush=True)
                    if key is not None and key != "fit":
                        queue.insert(0, name)
                    elif key == "fit" or key is None:
                        with open(path, "a") as handle:
                            _emit(handle, {"type": marker})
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
                if key == "fit" or key is None:
                    with open(path, "a") as handle:
                        _emit(handle, {"type": marker})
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
        recalls: dict[str, dict] = {}
        retimes: dict[str, dict] = {}
        commits: set[str | None] = set()
        with open(path) as handle:
            for line in handle:
                record = json.loads(line)
                if record["type"] in CALLS:
                    commits.add(record.get("commit"))
                if record["type"] == "case":
                    meta = record
                elif record["type"] == "call":
                    calls[record["key"]] = record
                elif record["type"] == "recheck" and record["key"] in calls:
                    calls[record["key"]]["equal_at"] = record["equal_at"]
                elif record["type"] == "recall":
                    recalls[record["key"]] = record
                elif record["type"] == "retime":
                    retimes[record["key"]] = record
        if meta:
            cases[meta["case"]] = {
                "meta": meta,
                "calls": calls,
                "recalls": recalls,
                "retimes": retimes,
                "commits": commits,
            }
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
_EL_1638 = (
    "Empirical-likelihood bounds of the non-parametric estimates "
    "(10 Dec 2026, #1638)"
)
#: Refusals a decision records the wording of but does not close: the
#: maintainer is to rule whether the kind is to be built. (model class or
#: case, bound function or "*", kind) -> what is open.
NEEDS_RULING: dict[tuple[str, str, str], str] = {
    ("QuantileRegressionModel", "*", "wald"): (
        "#1637 part c records why the refusal is worded as it is (neither "
        "Peng and Huang 2008 nor Portnoy 2003 estimate the conditional "
        "density the covariance needs; both resample), not that a Wald "
        "bound cannot be built (a kernel estimate of the density would "
        "give one)"
    ),
}

_EE = (
    "the estimating-equation fits' likelihood-ratio rows are closed by "
    "#1637 part c, a decision about how the refusal is worded; an "
    "empirical-likelihood bound exists in the literature for the rank "
    "estimator (Zhou 2005, Biometrika) and may for the others: is the "
    "kind to be built?"
)
for _cls in (
    "AalenAdditiveModel",
    "CoxAalenModel",
    "BuckleyJamesModel",
    "RankAFTModel",
    "QuantileRegressionModel",
):
    NEEDS_RULING[(_cls, "*", "lr")] = _EE

_1636 = "Copula profile-likelihood bounds (11 Dec 2026, #1636)"
_1641D = "No Wald bound on the CoxNPMLE curves (10 Dec 2026, #1641 part d)"
_1730 = (
    "The parametric bootstrap, `method='parametric_bootstrap'` "
    "(12 Dec 2026, #1730)"
)
#: (case or class, bound function or "*", kind) -> (the decision's
#: heading, words its refusal must have): a cell is closed only where its
#: refusal gives the decision's own reason, so a key cannot close a cell
#: refused for another reason (the vines' cb, whose refusal is that the
#: joint sf is not computed, is not #1636's).
CLOSED_BY_DECISION: dict[tuple[str, str, str], tuple[str, str]] = {
    ("Beta4", "*", "lr"): (
        "A Beta4 fit with no finite maximum refuses its likelihood-ratio "
        "bounds (17 Dec 2026, #1862)",
        r"likelihood is unbounded",
    ),
    **{
        ("Beta4", "*", kind): (
            "Every bound refuses on a Beta4 fit with no finite maximum "
            "(19 Dec 2026, #1862)",
            r"no bound on this fit, of any kind",
        )
        for kind in ("wald", "bootstrap", "bca")
    },
    ("CopulaModel", "*", "lr"): (
        _1636,
        r"two-stage \(IFM\)|pseudo-likelihood of the ranks",
    ),
    ("DegradationModel", "cb", "lr"): (
        "Degradation bounds (11 Dec 2026, #1633 part c1)",
        r"pseudo failure times",
    ),
    ("AalenAdditiveModel", "*", "lr"): (_REASONS_1637C, r"least-squares"),
    ("CoxAalenModel", "*", "lr"): (_REASONS_1637C, r"score equations"),
    ("BuckleyJamesModel", "*", "lr"): (
        _REASONS_1637C,
        r"estimating equation",
    ),
    ("RankAFTModel", "*", "lr"): (_REASONS_1637C, r"estimating equation"),
    ("QuantileRegressionModel", "*", "lr"): (
        _REASONS_1637C,
        r"estimating equations",
    ),
    ("CompetingRisks[interval]", "cb", "lr"): (
        _REASONS_1637C,
        r"no likelihood-ratio limit is known",
    ),
    ("CompetingRisks[interval]", "cb", "wald"): (
        _REASONS_1637C,
        r"n\^\(1/3\)",
    ),
    ("CoxPH[interval]", "cb", "wald"): (_1641D, r"n\^\(1/3\)"),
    ("CoxPH[interval, causes]", "cb", "wald"): (_1641D, r"n\^\(1/3\)"),
    # (#1638 covers cb, quantile_cb and median_cb; cs_cb is not in it)
    ("Turnbull", "cb", "lr"): (_EL_1638, r"Banerjee and Wellner"),
    ("Turnbull", "quantile_cb", "lr"): (_EL_1638, r"Banerjee and Wellner"),
    ("Turnbull", "median_cb", "lr"): (_EL_1638, r"Banerjee and Wellner"),
    ("JelinskiMorandaModel", "*", "bootstrap"): (_1730, r"one campaign"),
    ("LittlewoodVerrallModel", "*", "bootstrap"): (_1730, r"one campaign"),
}
#: the keys that closed a cell in the last build (one that closes none is
#: reported)
CLOSED_USED: set = set()

_RESTORATION_DOC = (
    "docs/Recurrent Event Modelling with SurPyval.rst (a restoration "
    "parameter on the edge of its range has no standard error)"
)
_AMH_DOC = (
    "docs/Multivariate Modelling with SurPyval.rst (a parameter on a bound "
    "of its space, an AMH theta of 1, has no Wald interval)"
)
_AMH_CB_DOC = (
    "CopulaModel.cb's docstring (a delta-method variance that is not "
    "positive gives nan, with a warning)"
)
_T_NU_DOC = (
    "CopulaModel.param_cb's warning (a Student-t's nu that ran off to its "
    "limit, the Gaussian copula, has no Wald interval)"
)
_WALD_PD = (
    r"The Wald confidence bound on the parameter '{name}' is undefined: "
    r"its variance from the inverse observed information is \S+, so the "
    r"information matrix is not positive definite"
)
_OFFSET_LR = (
    "docs/Parametric SurPyval Modelling.rst (an offset model's region that "
    "reaches the offset at the first failure: the bounds on functions of "
    "the model are nan, with a warning)",
    r"The likelihood-ratio region of this offset model at this level "
    r"reaches the first failure with its offset, where the likelihood is "
    r"unbounded",
)
#: (case or class, bound function or "*", kind) -> (where the package
#: documents the nan, words its warning must have): a call whose every
#: number is nan, with a warning that matches, is DOCUMENTED, not
#: unexplained. Each warning says why and names a bound that gives a
#: finite answer on the same fit; each entry was confirmed on a call of
#: the case before it was added. A nan with no warning, or with other
#: words, stays unexplained.
DOCUMENTED_NAN: dict[tuple[str, str, str], tuple[str, str]] = {
    # a mean infinite at the estimate (a falling Cox-Lewis intensity) but
    # finite at other parameters: no value for the delta method to work
    # from, so the Wald bounds are nan, as a likelihood-ratio bound is
    # where its function is not finite at the estimate (#1306)
    ("CoxLewis", "next_failure_mean_cb", "wald"): (
        "ParametricRecurrenceModel.next_failure_mean_cb's docstring (where "
        "the mean is infinite at the estimate but finite elsewhere, the "
        "Wald bounds are nan: use method='lr')",
        r"The mean time to the next failure is infinite at the estimate "
        r"for \d+ of the \d+ units, but finite at other parameters",
    ),
    # the AMH copula's theta on the edge of its support (-1, 1)
    **{
        ("AMHCopula", fn, "wald"): (
            _AMH_DOC,
            r"The Wald confidence bound on the parameter 'theta' is "
            r"undefined: the estimate \S+ is on the edge of its support",
        )
        for fn in ("param_cb", "kendall_tau_cb", "spearman_rho_cb")
    },
    # ... and so a negative delta-method variance of its joint functions
    ("AMHCopula", "cb", "wald"): (
        _AMH_CB_DOC,
        r"The Wald confidence bound on \w+ at x = .* is undefined: its "
        r"delta-method variance is negative or not finite",
    ),
    # a Student-t's nu that ran off, where the copula is the Gaussian
    **{
        (case, "param_cb", "wald"): (
            _T_NU_DOC,
            r"The Wald confidence bound on the parameter 'nu' is undefined: "
            r"it ran off to its limit",
        )
        for case in ("StudentTCopula", "StudentTCopula[D=3]")
    },
    # the restoration parameter at the edge of its range: its variance
    # from the inverse information is not finite
    ("ARA", "param_cb", "wald"): (
        _RESTORATION_DOC,
        _WALD_PD.format(name="rho"),
    ),
    ("ARI", "param_cb", "wald"): (
        _RESTORATION_DOC,
        _WALD_PD.format(name="rho"),
    ),
    ("GeneralizedRenewal", "param_cb", "wald"): (
        _RESTORATION_DOC,
        _WALD_PD.format(name="q"),
    ),
    ("GeneralizedRenewal[kijima ii]", "param_cb", "wald"): (
        _RESTORATION_DOC,
        _WALD_PD.format(name="q"),
    ),
    ("Weibull[offset]", "*", "lr"): _OFFSET_LR,
    ("Gamma[offset]", "*", "lr"): _OFFSET_LR,
}
#: the DOCUMENTED_NAN keys that matched a call in the last build (one that
#: matches none is reported)
DOCUMENTED_USED: set = set()


def documented_nan(
    case: str | None,
    cls: str | None,
    function: str,
    kind: str | None,
    warnings_seen: list[str] | None,
) -> tuple[str, str] | None:
    """Where the package documents a nan bound of ``kind`` on
    ``function`` of case ``case`` (of class ``cls``) that came with the
    warnings ``warnings_seen``, and the warning that says so, or None:
    the first entry of :data:`DOCUMENTED_NAN` for the case, then the
    class, for the function, then "*", whose words one of the warnings
    has (the first such warning)."""
    texts = [" ".join(str(w).split()) for w in warnings_seen or ()]
    if kind is None:
        return None
    for name in (case, cls):
        if name is None:
            continue
        for fn in (function, "*"):
            key = (name, fn, kind)
            found = DOCUMENTED_NAN.get(key)
            if not found:
                continue
            for text in texts:
                if re.search(found[1], text):
                    DOCUMENTED_USED.add(key)
                    return found[0], text
    return None


def unused_documented_nan() -> list[str]:
    """The DOCUMENTED_NAN keys no call matched in the last build."""
    return sorted(str(k) for k in set(DOCUMENTED_NAN) - DOCUMENTED_USED)


def closing_decision(case, cls, function, kind, message=""):
    """The DECISIONS.md heading that closes ``kind`` on ``function`` of
    case ``case`` (of class ``cls``) where the refusal ``message`` gives
    the decision's reason, or None."""
    text = " ".join(message.split())
    for name in (case, cls):
        for fn in (function, "*"):
            key = (name, fn, kind)
            found = CLOSED_BY_DECISION.get(key)
            if found and re.search(found[1], text):
                CLOSED_USED.add(key)
                return found[0]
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


# ---------------------------------------------------------------------------
# Evidence: hand-kept tables, each entry read and confirmed
# ---------------------------------------------------------------------------
_T = "surpyval/tests/"
_P = _T + "univariate/parametric/"
_R = _T + "reference/"

#: (case, bound function, target or None or "*", kind) -> the test that
#: compares that kind of bound, for that model, with an independent
#: reference: a closed form, exact arithmetic, another package's
#: published value, an independent profile or the ideal bootstrap
#: enumerated exactly. Each entry was opened and read; a test that only
#: checks a bound is finite, inside the range, or equal to another of the
#: package's own bounds is not one. Filled in as references are added; a
#: cell with none is "offered, no reference recorded", which says nothing
#: about whether one exists.
REFERENCE_TESTS: dict[tuple[str, str, Any, str], str] = {}


def _ref(cases, function, target, kind, node):
    for case in cases if isinstance(cases, tuple) else (cases,):
        REFERENCE_TESTS[(case, function, target, kind)] = node


_EXP = _P + "test_exact_intervals.py::"
# chi-square interval of the rate and the mean, complete data
_ref(
    ("Exponential", "Exponential[complete]"),
    "param_cb",
    None,
    "exact",
    _EXP + "test_exponential_complete_is_the_chi_square_interval",
)
_ref(
    ("Exponential", "Exponential[complete]"),
    "mean_cb",
    None,
    "exact",
    _EXP + "test_exponential_complete_is_the_chi_square_interval",
)
# every function at the ends of the rate's interval, in closed form
for _on in ("sf", "ff", "Hf", "hf"):
    _ref(
        ("Exponential", "Exponential[complete]"),
        "cb",
        _on,
        "exact",
        _EXP + "test_functions_are_the_function_at_the_parameter_ends",
    )
for _fn, _on in (
    ("quantile_cb", "qf"),
    ("mrl_cb", "mrl"),
    ("rmst_cb", None),
    ("cs_cb", None),
):
    _ref(
        ("Exponential", "Exponential[complete]"),
        _fn,
        _on,
        "exact",
        _EXP + "test_functions_are_the_function_at_the_parameter_ends",
    )
_ref(
    "Rayleigh",
    "param_cb",
    None,
    "exact",
    _EXP + "test_rayleigh_is_the_chi_square_interval",
)
_EX2 = _P + "test_exact_two_parameter.py::"
_ref(
    "Normal",
    "param_cb",
    None,
    "exact",
    _EX2 + "test_normal_mu_and_sigma_are_t_and_chi_square",
)
_ref(
    "Normal",
    "mean_cb",
    None,
    "exact",
    _EX2 + "test_normal_mu_and_sigma_are_t_and_chi_square",
)
# one-sided tolerance factors, Natrella (1963) Table A-7
_ref(
    "Normal",
    "quantile_cb",
    "qf",
    "exact",
    _EX2 + "test_normal_lower_quantile_bound_is_the_tolerance_factor",
)
_ref(
    "Uniform",
    "param_cb",
    None,
    "exact",
    _EX2 + "test_uniform_ends_are_the_beta_pivots",
)
# Clopper-Pearson, against scipy's binomtest
_ref(
    ("Bernoulli", "Binomial", "FixedEventProbability"),
    "param_cb",
    None,
    "exact",
    _P + "test_binomial.py::test_580_exact_bounds_are_clopper_pearson",
)
# the binomial deviance in closed form at the bounds
_ref(
    ("Bernoulli", "Binomial", "FixedEventProbability"),
    "param_cb",
    None,
    "lr",
    _P + "test_binomial.py::test_580_lr_bounds_sit_on_the_deviance_contour",
)
# the Exponential's likelihood-ratio interval by Lambert W
_ref(
    ("Exponential", "Exponential[complete]"),
    "param_cb",
    None,
    "lr",
    _P + "test_profile_bounds.py::"
    "test_exponential_fit_agrees_with_the_front_door",
)
# a saturated ExponentialPH: each group's exponential deviance, brentq
_ref(
    "ExponentialPH",
    "rmst_cb",
    None,
    "lr",
    _P + "test_rmst.py::"
    "test_1632_regression_rmst_lr_is_the_closed_form_profile",
)
# flexsurv's RMST and its interval on the lung data
for _case in ("Weibull", "Exponential", "LogNormal", "LogLogistic", "Gamma"):
    _ref(
        _case,
        "rmst_cb",
        None,
        "wald",
        _R + "test_rmst.py::test_univariate_rmst_matches_r",
    )
# the proportional-intensity HPP's coefficient and group rate, by brentq
for _fn, _on in (("param_cb", None), ("cif_cb", "cif"), ("iif_cb", "iif")):
    _ref(
        "ProportionalIntensityHPP",
        _fn,
        _on,
        "lr",
        _T + "recurrent/test_regression_recurrent_bounds.py::"
        "test_pi_coefficient_and_group_rate_are_the_closed_forms",
    )
# the ideal bootstrap of an HPP's rate, enumerated in fractions
_ref(
    "HPP",
    "param_cb",
    None,
    "bootstrap",
    _T + "recurrent/test_parametric_recurrence_bounds.py::"
    "test_hpp_bootstrap_against_its_exact_distribution",
)
# the HPP's growth answers at the ends of the rate's interval
for _fn in ("expected_events_cb", "next_failure_sf_cb"):
    _ref(
        "HPP",
        _fn,
        None,
        "lr",
        _T + "recurrent/test_growth_answers.py::"
        "test_lr_bounds_on_an_hpp_are_the_rate_intervals_ends",
    )
# the time to the next failure: an HPP's at the ends of Garwood's
# interval, and Crow-AMSAA's delta method written out (#1306)
_NEXT = _T + "recurrent/test_next_failure_bounds.py::"
for _fn in ("next_failure_qf_cb", "next_failure_mean_cb"):
    _ref(
        "HPP",
        _fn,
        None,
        "exact",
        _NEXT + "test_an_hpp_s_exact_bounds_are_garwood_s",
    )
_ref(
    "CrowAMSAA",
    "next_failure_qf_cb",
    None,
    "wald",
    _NEXT + "test_the_wald_quantile_bounds_invert_the_delta_method",
)
_ref(
    "CrowAMSAA",
    "next_failure_mean_cb",
    None,
    "wald",
    _NEXT + "test_the_wald_mean_bounds_are_the_delta_method_on_its_log",
)
# the degradation processes' profiles in closed form
_ref(
    "WienerProcess",
    "param_cb",
    None,
    "lr",
    _T + "degradation/test_process_bounds.py::"
    "test_wiener_drift_profile_is_the_closed_form",
)
_ref(
    "GammaProcess",
    "param_cb",
    None,
    "lr",
    _T + "degradation/test_process_bounds.py::"
    "test_gamma_shape_profile_is_the_closed_form",
)
# the delta method written out against a dense reference fit
_ref(
    "DegradationAnalysis[linear]",
    "induced_cb",
    "*",
    "wald",
    _T + "degradation/test_induced_cb.py::"
    "test_the_wald_bound_is_the_delta_method_by_hand",
)
# independent exponential margins: the profile by its closed form
_ref(
    "IndependenceCopula",
    "cb",
    "sf",
    "lr",
    _T + "multivariate/test_copula_likelihood_ratio.py::"
    "test_joint_sf_of_independent_exponentials",
)
# R's survival::survfit (log-log) and km.ci's interval types
_ref(
    "KaplanMeier",
    "cb",
    "sf",
    "wald",
    _R + "test_nonparametric.py::test_kaplan_meier_matches_survfit",
)
_ref(
    "NelsonAalen",
    "cb",
    "sf",
    "wald",
    _R + "test_km_ci_types.py::test_pointwise_interval_matches_r",
)
_ref(
    "KaplanMeier",
    "quantile_cb",
    "qf",
    "wald",
    _R + "test_nonparametric.py::"
    "test_kaplan_meier_median_and_interval_match_survfit",
)
_ref(
    "KaplanMeier",
    "median_cb",
    None,
    "wald",
    _T + "univariate/nonparametric/test_median_cb.py::"
    "test_median_cb_matches_r_on_aml",
)
_ref(
    "NonParametricCounting",
    "mcf_cb",
    "*",
    "wald",
    _R + "test_nonparametric.py::test_mcf_matches_survfit_with_id",
)
# the Nelson-Aalen empirical likelihood, by brentq on its closed form
_ref(
    "NelsonAalen",
    "cb",
    "Hf",
    "lr",
    _T + "univariate/nonparametric/test_empirical_likelihood.py::"
    "test_nelson_aalen_ties_weigh_each_event",
)
# the ideal bootstrap of a Kaplan-Meier fit, enumerated in fractions
_NPB = _T + "univariate/nonparametric/"
_ref(
    "KaplanMeier",
    "cb",
    "sf",
    "bootstrap",
    _NPB + "test_cb_bootstrap.py::"
    "test_bootstrap_cb_is_the_ideal_bootstraps_percentile_interval",
)
_ref(
    "KaplanMeier",
    "quantile_cb",
    "qf",
    "bootstrap",
    _NPB + "test_summary_bootstrap.py::"
    "test_quantile_cb_is_the_ideal_bootstraps_percentile_interval",
)
_ref(
    "KaplanMeier",
    "rmst",
    None,
    "bootstrap",
    _NPB + "test_summary_bootstrap.py::"
    "test_rmst_is_the_ideal_bootstraps_percentile_interval",
)
_ref(
    "KaplanMeier",
    "band",
    "sf",
    "bootstrap",
    _NPB + "test_bands_and_hazard.py::"
    "test_bootstrap_band_critical_value_is_the_exact_bootstrap_quantile",
)
# survival::coxph's survfit curve and its bounds
_ref(
    "CoxPH", "cb", "sf", "wald", _R + "test_cox_curve.py::test_bounds_match_r"
)
# R's survival in reversed time (Keiding and Gill)
_ref(
    "CoxPH[right-truncated]",
    "cb",
    "ff",
    "wald",
    _T + "univariate/regression/test_cox_npmle_wald.py::"
    "test_wald_is_r_survival_in_reversed_time",
)
# cmprsk::cuminc's Aalen variance
_ref(
    "CompetingRisks[Kaplan-Meier]",
    "cb",
    "cif",
    "wald",
    _R + "test_competing_risks.py::"
    "test_cumulative_incidence_variance_matches_cuminc",
)
# the ideal bootstrap of an Aalen-Johansen estimate, in fractions
_ref(
    "CompetingRisks[Kaplan-Meier]",
    "cb",
    "cif",
    "bootstrap",
    _R + "test_aj_bootstrap.py::"
    "test_competing_risks_percentile_is_the_ideal_quantile",
)
# survival's robust standard errors of the recurrent Cox curves
for _case in (
    "AndersenGill",
    "PrenticeWilliamsPeterson",
    "PrenticeWilliamsPeterson[gap]",
    "WeiLinWeissfeld",
):
    _ref(
        _case,
        "cif_cb",
        "*",
        "wald",
        _R + "test_recurrent_cox_bounds.py::"
        "test_robust_standard_error_matches_r",
    )
for _fn in ("cif_cb", "total_cif_cb"):
    _ref(
        "CauseSpecificAndersenGill",
        _fn,
        "*",
        "wald",
        _R + "test_recurrent_cause_cox.py::"
        "test_curves_and_their_robust_standard_errors",
    )
# msm's mean sojourn interval and profile intervals
_ref(
    "PanelMultiState",
    "sojourn_cb",
    None,
    "wald",
    _R + "test_multistate_panel.py::test_panel_mean_sojourn",
)
_ref(
    "PanelMultiState",
    "param_cb",
    None,
    "lr",
    _T + "multistate/test_panel_bounds.py::"
    "test_intensity_lr_bounds_are_msms_profile",
)
_ref(
    "PanelMultiStateRegression",
    "param_cb",
    None,
    "lr",
    _T + "multistate/test_panel_bounds.py::"
    "test_coefficient_lr_bounds_are_msms_profile",
)
# two states: the binomial deviance's roots in closed form
for _fn, _on in (("cb", "occupancy"), ("sojourn_cb", None)):
    _ref(
        "PanelMultiState",
        _fn,
        _on,
        "lr",
        _T + "multistate/test_panel_bounds.py::"
        "test_two_states_lr_bounds_are_the_binomial_deviance_roots",
    )
# two states: the bootstrap's refits in closed form
for _fn, _on in (("cb", "occupancy"), ("length_of_stay_cb", "*")):
    _ref(
        "ParametricPanelMultiState",
        _fn,
        _on,
        "bootstrap",
        _T + "multistate/test_parametric_panel_bootstrap.py::"
        "test_two_states_bootstrap_is_the_closed_form_refits",
    )
# the ideal bootstrap of the net survival, in fractions
_ref(
    "RelativeSurvival",
    "cb",
    "sf",
    "bootstrap",
    _T + "univariate/test_relative_survival_bootstrap.py::"
    "test_bootstrap_is_the_ideal_bootstraps_percentile_interval",
)
# R's likelihood-ratio interval of a discrete-time coefficient
_ref(
    "DiscreteTimeRegression",
    "param_cb",
    None,
    "lr",
    _R + "test_discrete_time_regression.py::"
    "test_likelihood_ratio_bounds_on_a_coefficient",
)
# R's Buckley-James variance (rms::bj)
_ref(
    "BuckleyJames",
    "param_cb",
    None,
    "wald",
    _T + "univariate/regression/test_buckley_james.py::"
    "test_buckley_james_wald_bound_is_coef_plus_or_minus_z_se",
)
# flexsurvcure's cure fraction and its Wald bounds
_ref(
    "WeibullPromotionTimeCure",
    "param_cb",
    None,
    "wald",
    _T + "univariate/regression/test_promotion_time_cure.py::"
    "test_against_flexsurvcure",
)

_C = _T + "calibration/"

#: (case, bound function, target, kind) -> the calibration study that
#: measures its coverage, as the study declares it (its model, function
#: and method in ``docs/_data/coverage_design.csv``, written from the
#: study's code). ``test_coverage_plain_families`` declares its own in
#: code and is read from there (:func:`_plain_family_studies`).
COVERAGE_STUDIES: dict[tuple[str, str, Any, str], str] = {}


def _cov(cases, functions, kind, node):
    for case in cases if isinstance(cases, tuple) else (cases,):
        for function, target in functions:
            COVERAGE_STUDIES[(case, function, target, kind)] = _C + node


_SF = ("cb", "sf")
_PARAM = ("param_cb", None)
_Q = ("quantile_cb", "qf")
for _d in ("Weibull", "LogNormal"):
    _cov(
        _d,
        (_PARAM, _SF, _Q),
        "bootstrap",
        f"test_coverage_bootstrap.py::test_bootstrap_coverage[{_d}-100]",
    )
    _cov(
        _d,
        (_PARAM, _SF, _Q),
        "bca",
        f"test_coverage_bootstrap.py::test_bca_coverage[{_d}-30]",
    )
    _cov(
        _d,
        (_PARAM, _SF, _Q, ("mean_cb", None)),
        "wald",
        f"test_coverage_parametric.py::test_wald_coverage[{_d}]",
    )
    _cov(
        _d,
        (_PARAM, _SF),
        "lr",
        f"test_coverage_parametric.py::test_likelihood_ratio_coverage[{_d}]",
    )
for _d in ("Gompertz", "InverseGaussian"):
    _cov(
        _d,
        (_SF, _Q, ("mean_cb", None), _PARAM),
        "wald",
        f"test_coverage_new_families.py::test_wald_coverage[{_d}]",
    )
    _cov(
        _d,
        (_PARAM,),
        "lr",
        f"test_coverage_new_families.py::test_likelihood_ratio_coverage[{_d}]",
    )
_cov(
    "GeneralizedGamma",
    (_SF, _Q, ("mean_cb", None), _PARAM),
    "wald",
    "test_coverage_generalized_gamma.py::test_wald_coverage",
)
_cov(
    "GeneralizedGamma",
    (_PARAM,),
    "lr",
    "test_coverage_generalized_gamma.py::test_likelihood_ratio_coverage",
)
for _case, _id in (
    ("Exponential[complete]", "Exponential[complete]"),
    ("Rayleigh", "Rayleigh[complete]"),
    ("Weibull[complete]", "Weibull[complete]"),
    ("Normal", "Normal[complete]"),
    ("Uniform", "Uniform[complete]"),
    ("LogNormal[complete]", "LogNormal[complete]"),
    ("Gumbel[complete]", "Gumbel[complete]"),
):
    _cov(
        _case,
        (_PARAM, _Q, _SF),
        "exact",
        "test_coverage_exact.py::test_exact_bounds_cover_at_their_level"
        f"[{_id}]",
    )
_cov(
    ("Poisson", "HPP"),
    (_PARAM,),
    "exact",
    "test_coverage_exact.py::test_exact_bounds_cover_at_their_level",
)
_cov(
    ("Weibull[MPP]",),
    (_Q, _SF),
    "pivotal",
    "test_coverage_pivotal.py::test_pivotal_bounds_cover",
)
_X = "test_coverage_extra_parameters.py::"
_cov(
    ("Weibull[lfp]", "Weibull[zi]", "Weibull[offset]"),
    (_PARAM, _SF),
    "lr",
    _X + "test_likelihood_ratio_coverage",
)
_cov(
    ("Weibull[lfp]", "Weibull[zi]"),
    (_PARAM, _SF, _Q),
    "bootstrap",
    _X + "test_bootstrap_coverage",
)
_cov(
    ("Weibull[lfp]", "LogNormal[lfp]"),
    (_PARAM, _SF, _Q),
    "bca",
    _X + "test_bca_coverage",
)
_D = "test_coverage_distributional.py::"
_cov(
    "WeibullDistributional",
    (_SF, _PARAM),
    "wald",
    _D + "test_wald_coverage_weibull_scale_and_shape",
)
_cov(
    "WeibullDistributional",
    (_PARAM,),
    "lr",
    _D + "test_likelihood_ratio_coverage_of_the_coefficients",
)
_cov(
    "WeibullDistributional",
    (_PARAM,),
    "bootstrap",
    _D + "test_bootstrap_coverage_of_the_shape_coefficient",
)
_cov(
    "LogNormalDistributional",
    (_PARAM,),
    "wald",
    _D + "test_wald_coverage_lognormal_location_and_spread",
)
_cov(
    "WeibullEquivalence",
    (_PARAM,),
    "wald",
    "test_coverage_equivalence.py::test_coverage_and_bias_of_k",
)
_cov(
    "WeibullEquivalence",
    (_PARAM,),
    "lr",
    "test_coverage_equivalence.py::test_coverage_and_bias_of_k",
)
_cov(
    "RelativeSurvival",
    (_SF,),
    "wald",
    "test_coverage_relative_survival.py::test_relative_survival_coverage",
)
_cov(
    "ExcessHazard",
    (_PARAM,),
    "wald",
    "test_coverage_relative_survival.py::test_relative_survival_coverage",
)
_cov(
    "WeibullZeroInflated",
    (_SF, _PARAM),
    "wald",
    "test_coverage_zero_inflated.py::test_wald_coverage_two_stage",
)
_cov(
    "WeibullMixtureCure",
    (_SF, _PARAM),
    "wald",
    "test_coverage_mixture_cure.py::test_wald_coverage_of_both_parts",
)
_cov(
    "WeibullPromotionTimeCure",
    (_SF, _PARAM),
    "wald",
    "test_coverage_promotion_time_cure.py::test_wald_coverage",
)
_cov(
    "PanelCountMCF",
    (("mcf_cb", "*"),),
    "bootstrap",
    "test_coverage_panel_count.py::test_mcf_bootstrap_coverage",
)
_cov(
    "PanelCountRegression",
    (_PARAM,),
    "bootstrap",
    "test_coverage_panel_count.py::test_regression_bootstrap_coverage",
)
_cov(
    "Dabrowska",
    (_SF,),
    "wald",
    "test_coverage_dabrowska.py::test_dabrowska_wald_coverage",
)
_cov(
    "Dabrowska",
    (_SF,),
    "bootstrap",
    "test_coverage_dabrowska.py::test_dabrowska_bootstrap_coverage",
)
_cov(
    "Dabrowska[prentice-cai]",
    (_SF,),
    "wald",
    "test_coverage_dabrowska_pc_ly.py::test_prentice_cai_wald_coverage",
)
_cov(
    "Dabrowska[lin-ying]",
    (_SF,),
    "wald",
    "test_coverage_dabrowska_pc_ly.py::test_lin_ying_wald_coverage",
)
for _c in ("Clayton", "Gumbel", "Frank", "Gaussian", "Joe", "AMH", "StudentT"):
    _cov(
        f"{_c}Copula",
        (_PARAM, _SF),
        "wald",
        f"test_coverage_copula.py::test_copula_bound_coverage[{_c}-IFM]",
    )
_cov(
    "ClaytonCopula[margins=KaplanMeier]",
    (_PARAM,),
    "wald",
    "test_coverage_copula.py::test_rank_based_bound_coverage",
)
_cov(
    "ClaytonCopula[margins=KaplanMeier]",
    (_PARAM, _SF),
    "bootstrap",
    "test_coverage_copula.py::test_case_bootstrap_coverage_censored",
)
_cov(
    (
        "GaussianCopula[D=3]",
        "GaussianCopula[D=3,exchangeable]",
        "StudentTCopula[D=3]",
    ),
    (_PARAM, _SF),
    "wald",
    "test_coverage_copula_nd.py::test_copula_of_three_series_bound_coverage",
)
_cov(
    "VineCopula[D=3,censored]",
    (_PARAM,),
    "wald",
    "test_coverage_vine_censored.py::"
    "test_vine_censored_in_its_ends_bound_coverage",
)
_NP = "test_coverage_nonparametric.py::"
for _d in ("KaplanMeier", "NelsonAalen", "FlemingHarrington"):
    _cov(_d, (_SF,), "wald", _NP + f"test_pointwise_coverage[{_d}]")
    _cov(
        _d,
        (_SF,),
        "lr",
        _NP + f"test_pointwise_coverage_empirical_likelihood[{_d}]",
    )
_cov(
    "Turnbull",
    (_SF,),
    "lr",
    _NP + "test_current_status_coverage_empirical_likelihood",
)
_cov(
    "KaplanMeier",
    (("band", "sf"),),
    "hall-wellner",
    _NP + "test_band_coverage[hall-wellner]",
)
_cov(
    "KaplanMeier", (("band", "sf"),), "nair", _NP + "test_band_coverage[nair]"
)
_cov(
    "KaplanMeier",
    (("band", "sf"),),
    "bootstrap",
    _NP + "test_bootstrap_band_coverage[100]",
)
_cov(
    "CompetingRisks[Kaplan-Meier]",
    (("cb", "cif"),),
    "wald",
    _NP + "test_competing_risks_cif_coverage",
)
_cov(
    "CompetingRisks[Kaplan-Meier]",
    (("rmtl", None),),
    "wald",
    _NP + "test_competing_risks_rmtl_coverage",
)
_cov(
    "ParametricCompetingRisks",
    (("rmtl", None),),
    "wald",
    _NP + "test_parametric_competing_risks_rmtl_coverage",
)
_RC = "test_coverage_recurrent.py::"
for _d in ("CrowAMSAA", "CoxLewis", "GoelOkumoto", "MusaOkumoto"):
    _cov(
        _d,
        (("cif_cb", "*"), ("iif_cb", "*"), _PARAM),
        "wald",
        _RC + f"test_nhpp_cif_cb_and_param_cb[{_d}]",
    )
_cov("Duane", (_PARAM,), "wald", _RC + "test_duane_param_cb_in_hours")
_cov(
    "CauseSpecificNHPP",
    (("total_cif_cb", "*"), ("total_iif_cb", "*")),
    "wald",
    _RC + "test_cause_specific_total_bounds",
)
_cov(
    "CrowAMSAA",
    (("mtbf_cb", "*"),),
    "exact",
    _RC + "test_578_crow_demonstrated_mtbf_bounds",
)
_cov(
    "AalenAdditive",
    (("cumulative_coefficients_cb", None),),
    "wald",
    "test_coverage_aalen.py::test_aalen_bias_and_coverage",
)
_cov(
    "CoxAalen",
    (_PARAM, ("cumulative_coefficients_cb", None)),
    "wald",
    "test_coverage_cox_aalen.py::test_cox_aalen_bias_and_coverage",
)
_cov(
    "ParametricCompetingRisks[interval]",
    (("cb", "cif"), _SF),
    "wald",
    "test_coverage_competing_risks_interval.py::"
    "test_wald_coverage_with_inspection_data",
)
_cov(
    "IntervalCoxPH",
    (_PARAM,),
    "wald",
    "test_coverage_interval_cox.py::test_wald_coverage",
)
_cov(
    "IntervalCoxPH",
    (_PARAM,),
    "lr",
    "test_coverage_interval_cox.py::test_likelihood_ratio_coverage",
)
_cov(
    ("ParametricMultiState",),
    (("cb", "occupancy"),),
    "wald",
    "test_coverage_multistate_parametric.py::"
    "test_coverage_of_the_occupancy_bounds",
)
_cov(
    "ParametricMultiStateRegression",
    (("cb", "occupancy"),),
    "wald",
    "test_coverage_multistate_parametric.py::"
    "test_coverage_of_the_regression_occupancy_bounds",
)
_cov(
    "ParametricMultiState[reset]",
    (("cb", "occupancy"), ("length_of_stay_cb", "*")),
    "wald",
    "test_coverage_semimarkov.py::"
    "test_coverage_of_occupancy_and_length_of_stay_bounds",
)
_cov(
    "FineGray[tl]",
    (("cb", "cif"),),
    "wald",
    "test_coverage_fine_gray_entry.py::"
    "test_fine_gray_entry_cif_wald_coverage",
)
_cov(
    "FineGray[tl]",
    (("cb", "cif"),),
    "bootstrap",
    "test_coverage_fine_gray_entry.py::"
    "test_fine_gray_entry_cif_bootstrap_coverage",
)
_cov(
    "DegradationAnalysis[linear]",
    (_SF,),
    "wald",
    "test_coverage_degradation.py::test_two_stage_band_coverage",
)
_LF = "test_coverage_laplace_frailty.py::"
_cov(
    "WeibullFrailty[inverse_gaussian]",
    (_PARAM,),
    "wald",
    _LF + "test_parametric_inverse_gaussian",
)
_cov(
    "WeibullFrailty[positive_stable]",
    (_PARAM,),
    "wald",
    _LF + "test_parametric_positive_stable",
)
_cov(
    "CoxFrailty[inverse_gaussian]",
    (_PARAM,),
    "wald",
    _LF + "test_cox_inverse_gaussian",
)
_cov(
    "CoxFrailty[positive_stable]",
    (_PARAM,),
    "wald",
    _LF + "test_cox_positive_stable",
)
_cov(
    "CrowAMSAA[frailty=inverse_gaussian]",
    (_PARAM,),
    "wald",
    _LF + "test_recurrent_inverse_gaussian",
)
_cov(
    "CrowAMSAA[frailty=gamma]",
    (_PARAM, ("cif_cb", "*")),
    "wald",
    "test_coverage_shared_frailty.py::test_gamma_recovery_and_coverage",
)
_cov(
    "CrowAMSAA[frailty=gamma]",
    (_PARAM,),
    "lr",
    "test_coverage_shared_frailty.py::test_gamma_recovery_and_coverage",
)
_RG = "test_coverage_regression.py::"
_cov(
    "FineGray",
    (("cb", "cif"),),
    "wald",
    _RG + "test_fine_gray_cif_wald_coverage",
)
_cov(
    "FineGray",
    (("cb", "cif"),),
    "bootstrap",
    _RG + "test_fine_gray_cif_bootstrap_coverage",
)
_cov(
    "ProportionalOdds",
    (_PARAM,),
    "wald",
    _RG + "test_proportional_odds_coefficient_coverage",
)
for _d in (
    "WeibullPH",
    "WeibullAFT",
    "LogNormalAFT",
    "WeibullPO",
    "WeibullAH",
):
    _cov(
        _d,
        (_PARAM,),
        "wald",
        _RG + f"test_parametric_regression_param_cb[{_d}]",
    )
_cov(
    ("RankAFT", "RankAFT[logrank]"),
    (_PARAM,),
    "wald",
    "test_coverage_rank_aft.py::test_rank_aft_bias_and_coverage",
)
_cov(
    "PanelMultiState",
    (_PARAM, ("cb", "occupancy"), ("sojourn_cb", None)),
    "wald",
    "test_coverage_multistate_panel.py::"
    "test_coverage_of_the_panel_model_bounds",
)
_cov(
    "PanelMultiState[misclassification]",
    (_PARAM, ("cb", "occupancy"), ("sojourn_cb", None)),
    "wald",
    "test_coverage_multistate_panel_misclassification.py::"
    "test_coverage_of_the_misclassification_model_bounds",
)
_cov(
    "GoelOkumoto",
    tuple(
        (f, "*")
        for f in (
            "remaining_faults_cb",
            "next_failure_sf_cb",
            "time_to_intensity_cb",
            "time_to_reliability_cb",
            "release_time_cb",
        )
    ),
    "wald",
    "test_coverage_growth_answers.py::test_growth_answers_coverage",
)
# the time to the next failure, by both of its kinds swept (#1306)
for _kind in ("wald", "lr"):
    _cov(
        "CrowAMSAA",
        (("next_failure_qf_cb", "*"), ("next_failure_mean_cb", "*")),
        _kind,
        "test_coverage_next_failure.py::"
        "test_next_failure_and_forecast_coverage",
    )
_cov(
    "CoxMixedEffects",
    (_PARAM,),
    "wald",
    "test_coverage_cox_mixed_effects.py::"
    "test_coverage_of_the_coefficient_and_the_variance",
)
_cov(
    "LandmarkCox",
    (("cb", "ff"),),
    "wald",
    "test_coverage_landmark.py::test_coverage_of_the_robust_intervals",
)


def _plain_family_studies():
    """The cells ``test_coverage_plain_families`` studies, read from its
    own declarations (``_studies``, ``_targets``, ``BCA_STUDIES``,
    ``PROBABILITY_METHODS``)."""
    import importlib

    module = importlib.import_module(
        "surpyval.tests.calibration.test_coverage_plain_families"
    )
    node = _C + "test_coverage_plain_families.py::"
    names = {
        "wald": "test_wald_coverage",
        "lr": "test_likelihood_ratio_coverage",
        "bootstrap": "test_bootstrap_coverage",
        "bca": "test_bca_coverage",
    }
    studies = [tuple(s) for s in module._studies()]
    studies += [(n, d, "bca") for n, d in module.BCA_STUDIES]
    out = {}
    for name, data, method in studies:
        cases = [name] + ([f"{name}[complete]"] if data == "complete" else [])
        for label in module._targets(name, method):
            head = label.split("@")[0]
            if head.startswith("param:"):
                key = ("param_cb", None)
            elif head in module.ON:
                key = ("cb", head)
            else:
                key = {
                    "quantile": ("quantile_cb", "qf"),
                    "mean": ("mean_cb", None),
                    "cs": ("cs_cb", None),
                    "rmst": ("rmst_cb", None),
                    "mrl": ("mrl_cb", "mrl"),
                }[head]
            for case in cases:
                out.setdefault(
                    (case, *key, method),
                    node + f"{names[method]}[{name}-{data}]",
                )
    for name in module.PROBABILITY:
        for method in module.PROBABILITY_METHODS:
            out.setdefault(
                (name, "param_cb", None, method),
                node + f"test_probability_models[{name}]",
            )
    return out


def evidence_for(case, function, target, kind, coverage):
    """("reference" | "coverage", node) for a cell, or (None, None)."""
    for table, label in (
        (REFERENCE_TESTS, "reference"),
        (coverage, "coverage"),
    ):
        for key in (
            (case, function, target, kind),
            (case, function, "*", kind),
        ):
            if key in table:
                return label, table[key]
    return None, None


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
    if found and not found.group(1).lower().startswith("use "):
        text = found.group(1)
    else:
        text = re.sub(r"^'method' must be .*?; got [^.]*?\.\s*", "", message)
    text = " ".join(text.split())
    return text[:200] + ("..." if len(text) > 200 else "")


def _aliased_part(call, part):
    """Whether ``call`` (a param_cb of parameter ``part``) is the bound
    on a coefficient the fit aliased: every number nan, with the
    package's warning naming ``part`` (:data:`ALIASED_WARNING`)."""
    result = call.get("result") or {}
    if part is None or not result.get("size"):
        return False
    if result.get("nan") != result.get("size"):
        return False
    start = ALIASED_WARNING.format(part)
    return any(w.startswith(start) for w in call.get("warnings") or [])


def _classify(
    call, row, default_call, problem_of, case=None, cls=None, part=None
):
    """The state of one call: (state, sub-state, detail). A call whose
    every number is nan is DOCUMENTED (the sub-state is where) when one
    of its warnings has the words of its :data:`DOCUMENTED_NAN` entry
    (looked up by ``case`` and ``cls``); otherwise it is unexplained. A
    param_cb of ``part``, a coefficient the fit aliased, is not
    applicable, as a parameter held fixed is."""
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
        if row["kind_of_bound"] == "param" and _aliased_part(call, part):
            # a coefficient the fit aliased: nan, saying so, whatever
            # the kind
            return NOT_APPLICABLE, "an aliased coefficient", ""
        if not result.get("finite") and not result.get("nan"):
            # every number infinite: an infinite estimate (a
            # limited-failure population's mean) or a region open to the
            # edge of the space, an honest answer
            return OFFERED, "infinite", ""
        if (
            result.get("size")
            and result.get("nan") == result.get("size")
            and call.get("warnings")
        ):
            found = documented_nan(
                case, cls, row["function"], kind, call["warnings"]
            )
            if found:
                # (the warning that matched, as the page shows it)
                return DOCUMENTED, found[0], found[1][:300]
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
        problem = problem_of(message, kind) if kind in KINDS else None
        sub = refusal_class(message)
        return REFUSED, sub, problem or ""
    if status in ("timeout", "killed"):
        return "slow", f"still running after {TIMEOUT:g} s", ""
    if status == "skipped":
        return SKIPPED, "not called: another parameter's ran out of time", ""
    if status == "error":
        return (
            UNEXPLAINED,
            f"raised {call.get('error')}",
            call.get("message", "")[:300],
        )
    return UNEXPLAINED, f"not called ({status})", ""


#: The rule that splits a refusal: it is NOT BUILT (a gap) where its own
#: words say the bound has not been built or computed for this model
#: (check_bound_method's generic reasons among them), or that its refusal
#: is a known or documented gap, and BY DESIGN where
#: they give a reason the bound does not exist for it (no likelihood to
#: profile, a cube-root limit, no pivot, ...). Read on the refusal's
#: reason, the message less its list of values and its "Use ..."
#: alternative. :func:`refusal_class` applies it; the test holds examples.
NOT_BUILT_TEXT = re.compile(
    r"\b(?:is|are) not (?:yet )?built\b"
    r"|\bnot (?:yet )?implemented\b"
    r"|\bno\b[^.;]*?\b(?:is|are) (?:built|offered)\b"
    r"|\b(?:is|are) built (?:only )?for\b[^.;]*\bnot for\b"
    r"|\bmethod='bca' is offered by\b"
    r"|\b(?:known|documented) gap\b",
    re.IGNORECASE,
)


#: Refusals the words of the rule do not settle, classed by hand with
#: the reason: reason text -> class.
REFUSAL_CLASS_BY_HAND = {
    # it is built for one kind of cause and not for this one, as the
    # recurrence models' "built for a CrowAMSAA model ..., not for this
    # model" says in full
    "an exact cif_cb is built for an HPP cause": "not built",
}


def refusal_class(message):
    """ "not built" or "by design": the class of a refusal, by the rule
    of :data:`NOT_BUILT_TEXT`, read on its reason (the clause after "has
    no ... bound:", or the message less its list of values) less its "Use
    ..." alternative."""
    text = " ".join(message.split())
    found = re.search(r"\bhas no [^:]*?\bbound\b[^:]*?: (.*)$", text)
    if found:
        text = found.group(1)
    else:
        text = re.sub(r"^'method' must be .*?; got [^.]*?\.\s*", "", text)
    text = " ".join(
        part
        for part in re.split(r"(?<=[.;])\s+", text)
        if not part.startswith(("Use ", "A bound is "))
    )
    for words, kind in REFUSAL_CLASS_BY_HAND.items():
        if words in text:
            return kind
    return "not built" if NOT_BUILT_TEXT.search(text) else "by design"


#: A parameter's call not made because an earlier parameter's ran out of
#: time (dropped from its cell when another parameter's was made).
SKIPPED = "skipped"

TIMEOUT = 60.0
RETIME_CAP = 300.0


def _merge(parts):
    """One cell from a param_cb's calls, one a parameter (a fixed
    parameter's left out)."""
    skipped = [p[3] for p in parts if p[0] == SKIPPED]
    estimated = [p for p in parts if p[0] not in (NOT_APPLICABLE, SKIPPED)]
    if skipped and not any(p[0] == UNEXPLAINED for p in estimated):
        # (not determined: an earlier parameter ran out of time, so these
        # were not called)
        return (
            "slow",
            "not called for "
            + ", ".join(repr(p) for p in skipped)
            + ": an earlier parameter's call ran out of time",
            "",
            skipped,
        )
    parts = estimated or parts[:1]
    states = [p[0] for p in parts]
    for state in (UNEXPLAINED, "slow"):
        if state in states:
            bad = [p for p in parts if p[0] == state]
            return bad[0][:3] + ([p[3] for p in bad],)
    if all(s == OFFERED for s in states):
        return parts[0][:3] + ([],)
    if OFFERED in states:
        # (a documented part merges as a refused part does: the cell is
        # offered, and the part is listed; Builder.cell keeps its document)
        refused = [p[3] for p in parts if p[0] != OFFERED]
        return (OFFERED, "", "", refused)
    if all(s == DOCUMENTED for s in states):
        return parts[0][:3] + ([p[3] for p in parts],)
    # nothing offered and not every part documented: the cell shows the
    # first part that is not documented (a refusal), wherever the
    # documented parts are; Builder.cell keeps those on the cell
    other = [p for p in parts if p[0] != DOCUMENTED]
    return other[0][:3] + ([],)


class _Builder:
    """The JSON from the cached calls, a case, a row and a cell at a
    time."""

    def __init__(self, cache, test_options, into=None):
        """``into``: the committed data, whose reasons and sources keep
        their numbers."""
        into = into or {"reasons": [], "sources": []}
        self.cache = cache
        self.T = test_options
        self.decisions = _decisions(ROOT / "DECISIONS.md")
        self.coverage = {**_plain_family_studies(), **COVERAGE_STUDIES}
        self.reasons: list[str] = list(into["reasons"])
        self._reason_id = {text: i for i, text in enumerate(self.reasons)}
        #: refusals by design that DECISIONS.md may close, for review
        self.candidates: set[tuple] = set()
        #: the tests and studies cited, by index
        self.sources: list[str] = list(into["sources"])
        self._source_id = {node: i for i, node in enumerate(self.sources)}
        #: the table entries that matched a row
        self.used: set[tuple] = set()
        self.rows_seen: set[tuple] = set()
        self.current = ""

    def source(self, node):
        if node not in self._source_id:
            self._source_id[node] = len(self.sources)
            self.sources.append(node)
        return self._source_id[node]

    def keep(self, text):
        if text not in self._reason_id:
            self._reason_id[text] = len(self.reasons)
            self.reasons.append(text)
        return self._reason_id[text]

    def case(self, name, data):
        meta, calls = data["meta"], data["calls"]
        self.recalls, self.retimes = data["recalls"], data["retimes"]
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
        extras = calls.get("extras")
        if extras is None:
            entry["extras"] = "not collected (run extras)"
        if listing.get("undeclared"):
            entry["undeclared"] = listing["undeclared"]
        self.current = name
        rows = [dict(r, undeclared=False) for r in listing.get("rows", [])]
        rows += [
            dict(r, undeclared=True) for r in (extras or {}).get("rows", [])
        ]
        called = {r["function"] for r in rows}
        not_called = dict((extras or {}).get("not_called", {}))
        for attr, reason in listing.get("not_probed", {}).items():
            if attr not in called and attr not in not_called:
                not_called[attr] = (
                    "left out of the conformance sweep (NOT_SWEPT): " + reason
                )
        if not_called:
            entry["not_called"] = {
                k: self.keep(v) for k, v in sorted(not_called.items())
            }
        entry["rows"] = [self.row(row, calls, cls) for row in rows]
        return entry

    def row(self, row, calls, cls):
        fn, target = row["function"], row["target"]
        self.rows_seen.add((self.current, fn, target))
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
            "cells": {},
        }
        if row["undeclared"]:
            out["undeclared"] = True
        if row["variants"]:
            # (the first is the one called; the others are swept by the
            # conformance suite)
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
            cell = self.cell(row, out, calls, prefix, kind, cls)
            if cell is not None:
                out["cells"][str(kind) if kind else "default"] = cell
        unknown = _unknown_method(calls, prefix, row["parts"])
        if unknown:
            out["unknown_method"] = unknown
        return out

    def _call(self, calls, key, cell_notes):
        """The call of ``key``, as recalled or retimed where it was."""
        call = calls.get(key)
        if call is None:
            return None
        if key in self.recalls:
            again = self.recalls[key]
            cell_notes["n_boot"] = again["n_boot"]
            call = {**again["record"], "kind": call.get("kind")}
            if call.get("status") in ("timeout", "killed"):
                cell_notes["did_not_finish"] = call.get("seconds", 300.0)
        if key in self.retimes and call.get("status") in ("timeout", "killed"):
            again = self.retimes[key]
            record = again["record"]
            cell_notes["seconds"] = record.get("seconds")
            if record.get("status") in ("timeout", "killed"):
                cell_notes["did_not_finish"] = again["cap"]
            else:
                call = {**record, "kind": call.get("kind")}
        return call

    def cell(self, row, out, calls, prefix, kind, cls):
        parts, texts, messages, notes = [], {}, {}, {}
        documented: dict[str, tuple] = {}
        by_part: dict = {}
        for part in row["parts"]:
            own_notes: dict = {}
            call = self._call(calls, f"{prefix}{kind}|{part}", own_notes)
            by_part[part] = own_notes
            if call is None:
                parts.append((UNEXPLAINED, "not called (no record)", "", part))
                continue
            own = _part_default(calls, prefix, row, part)
            state = _classify(
                call,
                out if own is None else {**out, "default": own},
                calls.get(f"{prefix}None|{part}"),
                self.T._refusal_problem,
                case=self.current,
                cls=cls,
                part=part,
            )
            if kind in KINDS:
                ruling = needs_ruling(self.current, cls, row["function"], kind)
                if ruling and state[0] == REFUSED:
                    notes["needs_ruling"] = self.keep(ruling)
            if state[0] == REFUSED and kind in KINDS:
                cited = closing_decision(
                    self.current,
                    cls,
                    row["function"],
                    kind,
                    call.get("message", ""),
                )
                if cited:
                    state = (NOT_FEASIBLE, cited, state[2])
                elif state[1] == "by design":
                    names = {cls, self.current}
                    found = _decision_for(
                        self.decisions, sorted(names), kind, row["function"]
                    )
                    if found:
                        self.candidates.add(
                            (cls, row["function"], kind, found)
                        )
            parts.append((*state, part))
            if state[0] == DOCUMENTED:
                documented[part] = (state[1], state[2])
            if state[0] in (UNEXPLAINED, "slow", SKIPPED, DOCUMENTED):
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
        shown = refused_parts[0] if refused_parts else row["parts"][0]
        _shown_notes(cell, notes, by_part, shown, sub, row)
        for key in ("n_boot", "seconds", "did_not_finish", "needs_ruling"):
            if key in notes:
                cell[key] = notes[key]
        if state in (UNEXPLAINED, "slow", DOCUMENTED):
            # (the call of the part whose state and detail the cell shows)
            first = refused_parts[0] if refused_parts else None
            cell["call"] = texts.get(first) or next(iter(texts.values()), "")
        if documented and state != DOCUMENTED:
            # documented parts of a cell that shows another state (an
            # offered param_cb whose other parameters have a bound): the
            # page lists them with their document all the same
            first = next(iter(documented))
            cell["documented"] = {
                "parts": list(documented),
                "where": self.keep(documented[first][0]),
                "warning": self.keep(documented[first][1]),
                "call": texts.get(first, ""),
            }
        if messages and state in (REFUSED, NOT_FEASIBLE):
            message = next(iter(messages.values()))
            cell["reason"] = self.keep(_reason(message))
            if kind in KINDS:
                alt = self.alternative(message, kind, row, calls, prefix)
                if alt is not None:
                    cell["alternative"] = alt
        if state == OFFERED:
            evidence, node = evidence_for(
                self.current,
                row["function"],
                row["target"],
                str(kind) if kind else (out["default"] or "default"),
                self.coverage,
            )
            if evidence:
                cell["evidence"] = evidence
                cell["source"] = self.source(node)
        self._mark_used(row, kind, out)
        return cell

    def _mark_used(self, row, kind, out):
        k = str(kind) if kind else (out["default"] or "default")
        for target in (row["target"], "*"):
            self.used.add((self.current, row["function"], target, k))

    def alternative(self, message, kind, row, calls, prefix):
        """The first alternative a refusal names, and whether it gave a
        finite bound on this fit (its call in the matrix): ``[what,
        True | False | None]``, None where the matrix has no such call."""
        named = next(iter(self.T._named_methods(message, kind)), None)
        part = row["parts"][0] if row["parts"] else ""
        if named:
            call = calls.get(f"{prefix}{named}|{part}")
            what = f"method={named!r}"
        else:
            functions = self.T._named_functions(message)
            if not functions:
                return None
            name = functions[0]
            what = f"{name}(...)"
            call = None
            for key, value in calls.items():
                if key.startswith(f"{name}|") and key.split("|")[2] == "None":
                    call = value
                    break
        if call is None:
            return [what, None]
        result = call.get("result") or {}
        # (an infinite bound, as of a limited-failure population's mean, is
        # an answer; no number at all, or a NaN, is not)
        ok = call.get("status") == "returned" and bool(
            result.get("finite")
            or (result.get("size") and not result.get("nan"))
        )
        return [what, ok]


def _shown_notes(cell, notes, by_part, shown, sub, row):
    """Add to ``notes`` those of the part the cell shows (its state, call
    and detail are that part's), and the timing of the parameter that ran
    out of time where later ones were not called; mark a cell some of
    whose parts were called again."""
    notes.update(by_part.get(shown, {}))
    if sub.startswith("not called for"):
        for n in by_part.values():
            for key in ("seconds", "did_not_finish"):
                if key in n:
                    notes[key] = n[key]
    again = {
        part: (
            "did not finish"
            if "did_not_finish" in n
            else ("shown" if part == shown else "called again")
        )
        for part, n in by_part.items()
        if "n_boot" in n
    }
    if again and (len(row["parts"]) > 1 or "n_boot" not in notes):
        cell["recalled_parts"] = again


def needs_ruling(case, cls, function, kind):
    for name in (case, cls):
        for fn in (function, "*"):
            found = NEEDS_RULING.get((name, fn, kind))
            if found:
                return found
    return None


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
    into = json.loads(JSON_PATH.read_text()) if args.into else None
    builder = _Builder(_load_cache(args.cache), T, into)
    out_cases = [
        builder.case(name, data) for name, data in builder.cache.items()
    ]
    # the cells a user can check with coverage_check (cheap: fits only
    # the fixtures of the classes that have it)
    annotate_checks(out_cases, builder.keep)
    if into:
        out_cases = _put_into(into["cases"], out_cases)
        builder.rows_seen |= {
            (case["case"], row["function"], row["target"])
            for case in into["cases"]
            if case["case"] not in builder.cache
            for row in case["rows"]
        }
    # every evidence entry names a row of the matrix (a misspelt case or
    # target would credit nothing, silently)
    tables = {**REFERENCE_TESTS, **COVERAGE_STUDIES}
    stray = sorted(
        str(key)
        for key in tables
        if (key[0], key[1]) not in {(c, f) for c, f, _ in builder.rows_seen}
        or (
            key[2] != "*" and (key[0], key[1], key[2]) not in builder.rows_seen
        )
    )
    if stray:
        raise SystemExit(
            "evidence entries that match no row of the matrix: "
            + "; ".join(stray)
        )
    made_on = _made_on(builder.cache)
    if into:
        made_on = sorted(
            {*made_on, *into.get("calls_made_on", [None])}, key=str
        )
    data = {
        "about": (
            "The bounds coverage matrix: every case of the conformance "
            "registry, every bound method its fit has, every kind of "
            "bound, as the code answered when called. Written by "
            "scripts/bounds_matrix.py build; docs/Bounds Matrix.rst is "
            "rendered from it (the lists, totals and the survey's view "
            "are derived when rendering: bounds_matrix.py survey prints "
            "the last)."
        ),
        # (with --into, the rest of the data stays as of its own commit)
        "commit": args.commit
        or (into["commit"] if into else _git("rev-parse", "HEAD")),
        "calls_made_on": made_on,
        "date": args.date
        or (into["date"] if into else time.strftime("%Y-%m-%d")),
        "settings": {
            "timeout_seconds": TIMEOUT,
            "retime_cap_seconds": RETIME_CAP,
            "n_boot": N_BOOT,
            "n_boot_recalled": (
                "the registry's n_boot for that bound, or 200 where it "
                "sets none"
            ),
            "random_state": 0,
            "alpha_ci": "the default",
            "query": (
                "a function at the middle time of the case's query (every "
                "time of it where the middle gives no finite number); "
                "param_cb of every parameter; a summary with the first "
                "argument tuple; an undeclared method with arguments made "
                "from its signature"
            ),
        },
        "kinds": list(KINDS),
        "groups": {g: list(k) for g, k in GROUPS.items()},
        "families": list(FAMILIES),
        "reasons": builder.reasons,
        "sources": builder.sources,
        "cases": out_cases,
    }
    unused = sorted(str(k) for k in set(CLOSED_BY_DECISION) - CLOSED_USED)
    if unused and not into:
        print(
            "CLOSED_BY_DECISION keys that closed no cell: " + "; ".join(unused)
        )
    unused = unused_documented_nan()
    if unused and not into:
        print("DOCUMENTED_NAN keys that matched no call: " + "; ".join(unused))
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


def _put_into(cases, new):
    """The committed ``cases`` with the ``new`` ones in the place of those
    of their names, or added, in the order of a whole build's."""
    found = {case["case"]: case for case in [*cases, *new]}
    return [found[name] for name in sorted(found, key=_file_name)]


def _made_on(cache):
    """The commits the calls of ``cache`` were made on, None among them
    where a call has none recorded."""
    found: set = set()
    for case in cache.values():
        found |= (case or {}).get("commits", {None})
    return sorted(found, key=str)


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
    if function in ("band", "bootstrap_cb") or lik in ("posterior", "none"):
        # (a band is no pointwise bound; bootstrap_cb was the name of
        # cb(method='bootstrap') until v0.34)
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


class _Lister:
    """The page's lists, a cell and a case at a time."""

    def __init__(self, data):
        self.reasons = data["reasons"]
        self.gaps: dict[tuple, dict] = {}
        self.lacking: dict[tuple, dict] = {}
        self.unreferenced: dict[tuple, dict] = {}
        self.broken: dict[tuple, dict] = {}
        self.unchecked: dict[tuple, dict] = {}
        self.checked: set = set()
        self.ruling: dict[tuple, dict] = {}
        self.took: list = []
        self.recalled: list = []
        self.unexplained = []
        self.documented: list[dict] = []
        self.slow = []
        self.disagreements = []
        self.undeclared, self.not_called = [], []

    def _item(self, case, label, kind, cell):
        """A cell of the unexplained or the slow list."""
        state = cell["state"]
        item = {
            "case": case["case"],
            "function": label,
            "kind": kind,
            "what": cell.get("sub", ""),
            "call": cell.get("call", ""),
        }
        if "detail" in cell:
            item["detail"] = self.reasons[cell["detail"]]
        if "n_boot" in cell:
            item["n_boot"] = cell["n_boot"]
        if "did_not_finish" in cell and item["what"].startswith(
            "not called for"
        ):
            item["what"] += (
                "; that one did not finish in "
                f"{cell['did_not_finish']:g} s alone"
            )
        elif "did_not_finish" in cell:
            item["what"] = f"did not finish in {cell['did_not_finish']:g} s"
        elif "seconds" in cell and state == "slow":
            item["what"] += f"; alone: {cell['seconds']:.0f} s"
        return item

    def cell(self, case, row, kind, cell):
        cls = case["model_class"]
        names = {cls} | {_short(f) for f in case["fitters"]}
        label = _label(row)
        state = cell["state"]
        if state == UNEXPLAINED or state == "slow":
            item = self._item(case, label, kind, cell)
            (self.slow if state == "slow" else self.unexplained).append(item)
        if state == DOCUMENTED:
            item = {
                "case": case["case"],
                "function": label,
                "kind": kind,
                "where": cell.get("sub", ""),
                "call": cell.get("call", ""),
                "cell": state,
            }
            if "detail" in cell:
                item["warning"] = self.reasons[cell["detail"]]
            self.documented.append(item)
        elif "documented" in cell:
            part = cell["documented"]
            self.documented.append(
                {
                    "case": case["case"],
                    "function": label,
                    "kind": kind,
                    "where": self.reasons[part["where"]],
                    "call": part["call"],
                    "warning": self.reasons[part["warning"]],
                    "cell": state,
                }
            )
        if "seconds" in cell and state != "slow":
            self.took.append(
                {
                    "case": case["case"],
                    "function": label,
                    "kind": kind,
                    "seconds": cell["seconds"],
                    "state": state,
                }
            )
        if "recalled_parts" in cell and "n_boot" not in cell:
            parts = cell["recalled_parts"]
            self.recalled.append(
                {
                    "case": case["case"],
                    "function": label,
                    "kind": kind,
                    "n_boot": 200,
                    "state": "called again for "
                    + ", ".join(
                        f"{p!r} ({v})" for p, v in sorted(parts.items())
                    )
                    + "; the others not (the run was stopped); the cell "
                    f"shows {state}",
                }
            )
        if "n_boot" in cell:
            self.recalled.append(
                {
                    "case": case["case"],
                    "function": label,
                    "kind": kind,
                    "n_boot": cell["n_boot"],
                    "state": state
                    + (
                        f" ({cell['sub']})"
                        if cell.get("sub") and state != OFFERED
                        else ""
                    ),
                }
            )
        alt = cell.get("alternative")
        if alt is not None and state in (REFUSED, NOT_FEASIBLE):
            bucket = (
                self.broken
                if alt[1] is False
                else (self.unchecked if alt[1] is None else None)
            )
            if bucket is not None:
                key = (case["case"], row["function"], kind, alt[0])
                bucket.setdefault(
                    key,
                    {
                        "case": case["case"],
                        "function": label,
                        "kind": kind,
                        "alternative": alt[0],
                    },
                )
            self.checked.add((cls, row["function"], kind, alt[0]))
        if "needs_ruling" in cell:
            item = self.ruling.setdefault(
                (cls, kind, cell["needs_ruling"]),
                {
                    "model_class": cls,
                    "kind": kind,
                    "why": self.reasons[cell["needs_ruling"]],
                    "functions": [],
                    "cases": [],
                },
            )
            for field, value in (
                ("functions", label),
                ("cases", case["case"]),
            ):
                if value not in item[field]:
                    item[field].append(value)
        reason = self.reasons[cell["reason"]] if "reason" in cell else ""
        judged = None
        if state == REFUSED and kind in KINDS:
            judged = feasibility(cls, names, row["function"], kind)
            if all(
                c["state"] in (REFUSED, NOT_FEASIBLE, DOCUMENTED)
                for c in row["cells"].values()
            ):
                # every kind refused: the function itself does not apply
                # to this fit (a stub naming another method), no gap of a
                # kind
                judged = None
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
            gap = self.gaps.setdefault(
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
            key = (cls, row["function"], kind, self.reasons[cell["detail"]])
            item = self.lacking.setdefault(
                key,
                {
                    "model_class": cls,
                    "function": row["function"],
                    "kind": kind,
                    "problem": self.reasons[cell["detail"]],
                    "cases": [],
                },
            )
            if case["case"] not in item["cases"]:
                item["cases"].append(case["case"])
        if state == OFFERED and not cell.get("evidence"):
            key = (cls, label, kind)
            item = self.unreferenced.setdefault(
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

    def case(self, case):
        for name, why in case.get("not_called", {}).items():
            self.not_called.append(
                {
                    "case": case["case"],
                    "function": name,
                    "why": self.reasons[why],
                }
            )
        declared_any: dict[str, set] = {}
        for row in case["rows"]:
            declared_any.setdefault(row["function"], set()).update(
                row["declared"]
            )
        for row in case["rows"]:
            if row.get("undeclared"):
                states = Counter(c["state"] for c in row["cells"].values())
                self.undeclared.append(
                    {
                        "case": case["case"],
                        "function": row["function"],
                        "states": dict(sorted(states.items())),
                    }
                )
            if not row["takes_method"] or row.get("undeclared"):
                if row.get("unknown_method"):
                    self.unexplained.append(
                        {
                            "case": case["case"],
                            "function": _label(row),
                            "kind": UNKNOWN,
                            "what": row["unknown_method"],
                            "call": f"model.{row['function']}(..., "
                            f"method={UNKNOWN!r})",
                        }
                    )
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
                        what += ": " + self.reasons[cell["reason"]]
                    self.disagreements.append(
                        {
                            "case": case["case"],
                            "function": _label(row),
                            "kind": kind,
                            "declared": "offered",
                            "observed": what,
                        }
                    )
                elif offered and kind not in declared_any[row["function"]]:
                    self.disagreements.append(
                        {
                            "case": case["case"],
                            "function": _label(row),
                            "kind": kind,
                            "declared": "not offered",
                            "observed": "offered",
                        }
                    )
            if row.get("unknown_method"):
                self.unexplained.append(
                    {
                        "case": case["case"],
                        "function": _label(row),
                        "kind": UNKNOWN,
                        "what": row["unknown_method"],
                        "call": f"model.{row['function']}(..., "
                        f"method={UNKNOWN!r})",
                    }
                )

    def result(self):
        ranked = sorted(
            self.gaps.values(),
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
                self.lacking.values(),
                key=lambda i: (i["model_class"], i["function"], i["kind"]),
            ),
            "offered_without_reference": sorted(
                self.unreferenced.values(),
                key=lambda i: (i["model_class"], i["function"], i["kind"]),
            ),
            "unexplained": self.unexplained,
            "documented": self.documented,
            "slow": self.slow,
            "disagreements": self.disagreements,
            "alternative_fails": list(self.broken.values()),
            "alternative_unchecked": list(self.unchecked.values()),
            "alternatives_checked": len(self.checked),
            "needs_ruling": list(self.ruling.values()),
            "undeclared": self.undeclared,
            "not_called": self.not_called,
            "finished_alone": self.took,
            "recalled": self.recalled,
        }


def _lists(data):
    lister = _Lister(data)
    for case, row, kind, cell in _iter_cells(data):
        lister.cell(case, row, kind, cell)
    for case in data["cases"]:
        lister.case(case)
    return lister.result()


# ---------------------------------------------------------------------------
# The coverage check a user can run on the fit (Parametric.coverage_check)
# ---------------------------------------------------------------------------
#: The matrix's (function, target) rows that ``coverage_check`` takes, and
#: the ``on=`` it checks each with (``_coverage_check.ON``).
CHECK_ON = {
    **{("cb", t): t for t in ("sf", "ff", "Hf", "hf", "df")},
    ("param_cb", None): "param",
    ("quantile_cb", "qf"): "quantile",
    ("mean_cb", None): "mean",
}
#: The model classes with a ``coverage_check`` (the maintainer's order of
#: 18 Dec 2026, DECISIONS.md: plain parametric models first, then the
#: parametric regressions).
CHECKABLE_CLASSES = ("Parametric", "ParametricRegressionModel")


def case_check(case_name, model_class, fit=None):
    """Why a user cannot run ``coverage_check`` on the case's fit (a
    sentence), or ``None`` where they can: the model class has no check
    yet, or ``_coverage_check.refusal`` refuses the fit's design (its
    data, censoring, options). Fits the case's fixture (``fit``, the
    registry's own fitting function, for tests) only for a class that has
    the check."""
    if model_class not in CHECKABLE_CLASSES:
        return (
            f"{model_class} has no coverage_check yet (plain parametric "
            "models and parametric regressions first; the other families "
            "follow, DECISIONS.md, 18 Dec 2026): simulate data sets from "
            "the fit by hand, refit each and count"
        )
    from surpyval.univariate.parametric import _coverage_check

    if fit is None:
        from surpyval.tests.conformance.registry import CASES
        from surpyval.tests.conformance.registry_families import fitted

        case = next(c for c in CASES if c.name == case_name)

        def fit():
            return fitted(case)

    try:
        model = fit()
    except Exception as error:  # the fixture is the registry's concern
        return f"the case's fit raised {type(error).__name__}: {error}"
    if not hasattr(model, "coverage_check"):
        return f"{type(model).__name__} has no coverage_check yet"
    return _coverage_check.refusal(model)


def cell_check(case_reason, row, cell):
    """``("yes", None)`` where a user can check an offered cell's coverage
    with ``coverage_check``, ``("no", reason)`` where they cannot, and
    ``None`` for a cell that is not offered (nothing to check)."""
    if cell.get("state") != OFFERED:
        return None
    if case_reason:
        return ("no", case_reason)
    if (row["function"], row.get("target")) not in CHECK_ON:
        what = row["function"] + (
            f" on {row['target']}" if row.get("target") else ""
        )
        return (
            "no",
            f"coverage_check does not take {what} yet (it checks cb on "
            "sf, ff, Hf, hf and df, param_cb, quantile_cb and mean_cb)",
        )
    return ("yes", None)


def annotate_checks(cases, keep, fit_of=None):
    """Mark every offered cell of ``cases`` (the JSON's) ``"check":
    "yes"`` or ``"no"`` with ``"check_reason"`` (an index ``keep`` gives
    the reason's text); ``fit_of(name)``, for tests, gives a case's fit
    function. Returns the cases."""
    for case in cases:
        if not case.get("rows"):
            continue
        fit = fit_of(case["case"]) if fit_of else None
        reason = case_check(case["case"], case["model_class"], fit)
        for row in case["rows"]:
            for cell in row["cells"].values():
                state = cell_check(reason, row, cell)
                cell.pop("check", None)
                cell.pop("check_reason", None)
                if state is None:
                    continue
                cell["check"] = state[0]
                if state[1]:
                    cell["check_reason"] = keep(state[1])
    return cases


def annotate(path):
    """``annotate``: the committed JSON with its offered cells marked
    (``annotate_checks``), its reasons extended, written back."""
    data = json.loads(path.read_text())
    reasons = data["reasons"]
    ids = {text: i for i, text in enumerate(reasons)}

    def keep(text):
        if text not in ids:
            ids[text] = len(reasons)
            reasons.append(text)
        return ids[text]

    annotate_checks(data["cases"], keep)
    path.write_text(dump(data))
    print(f"wrote {path.relative_to(ROOT)}")


def has_checks(data):
    """Whether the data mark the cells a user can check (built after the
    coverage check's column was added)."""
    return any(
        "check" in cell for _case, _row, _kind, cell in _iter_cells(data)
    )


def check_view(data):
    """By model class: the offered cells, those a user can check with
    ``coverage_check``, and the reasons for the others (with their cases),
    for the page and the survey."""
    reasons = data["reasons"]
    out: OrderedDict[str, dict] = OrderedDict()
    for case, _row, _kind, cell in _iter_cells(data):
        if "check" not in cell:
            continue
        entry = out.setdefault(
            case["model_class"],
            {"offered": 0, "checkable": 0, "reasons": OrderedDict()},
        )
        entry["offered"] += 1
        if cell["check"] == "yes":
            entry["checkable"] += 1
        else:
            why = reasons[cell["check_reason"]]
            names = entry["reasons"].setdefault(why, [])
            if case["case"] not in names:
                names.append(case["case"])
    return out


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
    interval is built for it", most models having none to build. A
    documented nan (DOCUMENTED) counts with them."""
    if cell["state"] in (NOT_FEASIBLE, DOCUMENTED):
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
    survey shows them. The ``band`` column reads a band row's cells, every
    kind of band, as the other columns read theirs: offered if one is,
    refused by design if every one is. A cell still running at the time
    limit is left out of its column's status and listed under ``slow``."""
    checks = check_view(data) if has_checks(data) else None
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
                        # every kind of band, read as the other columns
                        # are: a band refused by design is (#1938)
                        found = [
                            c
                            for c in row["cells"].values()
                            if c["state"] != NOT_APPLICABLE
                        ]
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
        survey_row = {
            "model": cls,
            "family": cases[0]["family"],
            "cases": len(cases),
            "bound_methods": functions,
            "cells": cells,
            "also_offers": also,
        }
        if checks is not None:
            entry = checks.get(cls)
            survey_row["user_check"] = (
                {
                    "offered": entry["offered"],
                    "checkable": entry["checkable"],
                }
                if entry
                else {"offered": 0, "checkable": 0}
            )
        rows.append(survey_row)
    return {"columns": list(SURVEY_COLUMNS), "rows": rows}


EVIDENCE_LABEL = {
    "reference": "reference recorded",
    "coverage": "coverage study recorded",
    None: "no reference recorded",
}


def _totals(data):
    totals: dict[str, Counter] = defaultdict(Counter)
    for _case, _row, kind, cell in _iter_cells(data):
        state = cell["state"]
        if state == DOCUMENTED:
            # (counted with the refusals by design; listed on its own)
            state = "refused (by design)"
        elif state == REFUSED:
            state = f"refused ({cell.get('sub')})"
        if state == OFFERED:
            state = "offered (" + EVIDENCE_LABEL[cell.get("evidence")] + ")"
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
    (
        "○",
        "refused by design: a ValueError whose reason says why the bound "
        "does not exist for this fit (no likelihood to profile, a "
        "cube-root limit, no pivot, ...)",
    ),
    (
        "◌",
        "refused as not built: a ValueError whose reason says the bound is "
        'not built for this fit ("is not built", "not implemented", '
        '"no ... is built" or "offered", "built for X, not for Y", '
        '"method=\'bca\' is offered by", a "known" or "documented gap"; '
        "check_bound_method's generic reasons among them; the script's "
        "refusal_class)",
    ),
    ("⊘", "not feasible: refused, and a decision in DECISIONS.md closes it"),
    (
        "∅",
        "undefined on this fit, documented: every number nan, with a "
        "warning that says why and that matches the script's "
        "DOCUMENTED_NAN entry for the case or class, function and kind "
        "(the page or docstring that documents it); counted with the "
        "refusals by design, and listed below. A documented parameter of a "
        "param_cb whose other parameters have a bound leaves the cell "
        "offered, as a refused one does, and is listed below too. A nan "
        "with no warning, or with other words, is unexplained",
    ),
    (
        "?",
        "unexplained: another exception, no finite number, or method= "
        "ignored (see the list below)",
    ),
    ("⧗", "still running at the time limit, and alone up to the cap"),
    (
        "r",
        "(after a symbol) a reference is recorded: a test in the script's "
        "REFERENCE_TESTS compares it with an independent reference",
    ),
    (
        "c",
        "(after a symbol) a coverage study is recorded: a calibration "
        "study declares it (COVERAGE_STUDIES, or the plain families' "
        "study's own declarations)",
    ),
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
    elif DOCUMENTED in states:
        base = "∅"
    elif "slow" in states and UNEXPLAINED not in states:
        return "⧗"
    else:
        return "?"
    evidence = {c.get("evidence") for c in cells}
    if "reference" in evidence:
        base += "r"
    elif "coverage" in evidence:
        base += "c"
    if UNEXPLAINED in states:
        base += "?"
    if "slow" in states:
        base += "⧗"
    return base


def _count(n, noun):
    """``n`` and ``noun``, plural where ``n`` is not 1."""
    return f"{n} {noun}" + ("" if n == 1 else "s")


def _cases_text(cases, limit=6):
    shown = ", ".join(cases[:limit])
    if len(cases) > limit:
        shown += f" (+{len(cases) - limit} more)"
    return shown


def _provenance(data):
    """What the page can say of the code its calls were made on."""
    text = (
        "Written by ``scripts/bounds_matrix.py`` from "
        "``docs/_data/bounds_matrix.json``, the data as of ``dev`` at commit "
        f"``{data['commit'][:12]}``, {data['date']}. "
    )
    made_on = data.get("calls_made_on", [None])
    known = [c for c in made_on if c]
    if known:
        # (the mark of uncommitted changes, if any, stays outside the hash)
        parts = [c.partition(" ") for c in known]
        names = [f"``{c[:12]}``{gap}{more}" for c, gap, more in parts]
        text += (
            f"The calls were made on the code of commit {', '.join(names)}"
            + ("." if None not in made_on else ", and others not recorded.")
        )
    else:
        text += (
            "The calls can have been made on earlier code: the data do not "
            "record the commit of each."
        )
    return text


def _not_timed_alone(data):
    """Which calls of the slow cells were not made again alone, counted
    from the cells: a cell's ``seconds`` is its call's time alone."""
    slow = [c for _, _, _, c in _iter_cells(data) if c["state"] == "slow"]
    later = [c for c in slow if c["sub"].startswith("not called for")]
    own = [c for c in slow if c not in later and "seconds" not in c]
    resampled = [c for c in own if "n_boot" in c]
    stopped = [c for c in later if "seconds" not in c]
    cap = f"{data['settings']['retime_cap_seconds']:g} s"
    text = (
        f"A call still running at the limit was timed again alone, up to {cap}"
    )
    left = [
        (len(own) - len(resampled), "still running at the limit"),
        (
            len(resampled),
            "a bootstrap that ran out of time when it was called again with "
            "more replicates",
        ),
        (
            len(stopped),
            "a ``param_cb`` stopped at the parameter that ran out of time",
        ),
    ]
    if own or stopped:
        text += (
            f", except in {len(own) + len(stopped)} of the cells listed "
            "below under that heading ("
            + "; ".join(f"{n}: {what}" for n, what in left if n)
            + ")"
        )
    text += "."
    if later:
        count = sum(len(c["refused_for"]) for c in later)
        text += (
            " After a parameter whose call ran out of time the later ones "
            f"were not called at all, not even alone: {count} parameters in "
            f"{len(later)} cells"
        )
        if len(later) > len(stopped):
            text += (
                " (the one that ran out was timed alone in "
                f"{len(later) - len(stopped)})"
            )
        text += "."
    return text


def render(data):
    data = {**data, "lists": _lists(data), "totals": _totals(data)}
    out = []
    add = out.append
    title = "Bounds Matrix"
    add(".. This page is written by scripts/bounds_matrix.py from")
    add("   docs/_data/bounds_matrix.json; do not edit it by hand.")
    add("")
    add(title)
    add("=" * len(title))
    add("")
    add(_provenance(data))
    add("")
    add(
        "Every model of the conformance registry, every bound method its "
        "fit has (those the registry declares, and the others found on the "
        "fitted model by name) and every kind of bound, as the code "
        "answered when each "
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
        "disagreement is listed. A bootstrap that gave no finite number at "
        f"{data['settings']['n_boot']} replicates was called again at "
        f"{data['settings']['n_boot_recalled']}, and a call still running "
        "at the limit was timed again alone, up to "
        f"{data['settings']['retime_cap_seconds']:g} s (not every one: see "
        "below)."
    )
    add("")
    add("What this page does not cover")
    add("-----------------------------")
    add("")
    add(
        "How far to trust a bound offered here, what its warnings mean and "
        "how to check one are in :doc:`Trusting a Bound`."
    )
    add("")
    add(
        "Only two-sided bounds are called: a one-sided bound (``bound="
        "'lower'`` or ``'upper'``) is not, though the conformance suite "
        "checks it is the matching end of the two-sided bound at twice the "
        "level. Only the first ``bound_type=`` / ``variance=`` / "
        "``interp=`` variant a row lists is called; the others are the "
        "conformance suite's sweeps. A function is called at one time of "
        "the query, so a bound offered at some times and refused or NaN at "
        'others can show either way. "Still running at the limit" depends '
        "on the machine and its load: the same call can finish under the "
        f"limit elsewhere. {_not_timed_alone(data)} "
        "The evidence marks (r, c) are recorded by hand, in the script's "
        "``REFERENCE_TESTS`` and ``COVERAGE_STUDIES``, and are filled in "
        "as references are added: a cell with none says that none is "
        "recorded, not that none exists."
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
    row_level = sum(1 for u in lists["unexplained"] if u["kind"] == UNKNOWN)
    documented = sum(1 for d in lists["documented"] if d["cell"] == DOCUMENTED)
    add(
        f"Gaps: {len(lists['gaps'])} (by class and kind); refusals that do "
        "not name the argument, the reason or an alternative: "
        f"{len(lists['refusals_lacking'])} (by class, function and kind); "
        "refusals whose named alternative gives no finite bound on the same "
        f"fit: {len(lists['alternative_fails'])} (by case, function, kind "
        f"and alternative, of {lists['alternatives_checked']} distinct "
        "alternatives checked); offered with no reference recorded: "
        f"{len(lists['offered_without_reference'])} (by class, function "
        "and kind); unexplained: "
        f"{len(lists['unexplained']) - row_level} cells, and {row_level} "
        "row whose method= is not checked; undefined on this fit, "
        f"documented: {_count(documented, 'cell')} (counted with the "
        "refusals by design), and "
        f"{_count(len(lists['documented']) - documented, 'offered cell')} "
        "with a documented parameter (counted as offered); still running "
        "at the limit: "
        f"{len(lists['slow'])} cells; disagreements with the registry: "
        f"{len(lists['disagreements'])} cells; bound methods the registry "
        f"does not declare: {len(lists['undeclared'])}; not called: "
        f"{len(lists['not_called'])} (case and method); for the "
        f"maintainer's ruling: {len(lists['needs_ruling'])}."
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
            fn = row["function"] + (
                " (undeclared)" if row.get("undeclared") else ""
            )
            item = own.setdefault(
                fn, {"cells": defaultdict(list), "targets": []}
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
    add("Offered, with no reference recorded")
    add("-----------------------------------")
    add("")
    add(
        "An offered kind with no entry in ``REFERENCE_TESTS`` or "
        "``COVERAGE_STUDIES``: no test or study is recorded for it yet. "
        "The tables are filled in by hand as each reference is opened and "
        "confirmed, so this list is an upper bound on what lacks one. By "
        "model class, each function and kind with its number of cases."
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
            if item.get("n_boot"):
                text += f" [at n_boot = {item['n_boot']}]"
            add(text)
        add("")
    _render_documented(lists, add)
    add("Still running at the limit")
    add("--------------------------")
    add("")
    if not lists["slow"]:
        add("None.")
    for item in lists["slow"]:
        add(
            f"- {_rst(item['case'])}: {_literal(item['call'])}: "
            f"{_rst(item['what'])}"
        )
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
    _render_more(data, add)


def _render_documented(lists: dict[str, Any], add: Any) -> None:
    """The cells undefined on this fit, as the package documents, by
    the document each cites."""
    add("Undefined on this fit: documented")
    add("---------------------------------")
    add("")
    add(
        "A call whose every number is nan, with a warning that says why "
        "and names a bound that works on the same fit, where the package "
        "documents that nan: the warning has the words of the script's "
        "``DOCUMENTED_NAN`` entry for the case or class, function and "
        "kind, which cites the document. Counted with the refusals by "
        "design in the totals and the survey's view. A parameter of a "
        "``param_cb`` whose other parameters have a bound merges as a "
        "refused parameter does: the cell is offered, and the parameter is "
        "listed here. By document, each call with its warning."
    )
    add("")
    if not lists["documented"]:
        add("None.")
        add("")
    by_where: OrderedDict[str, list] = OrderedDict()
    for item in sorted(lists["documented"], key=lambda i: i["where"]):
        by_where.setdefault(item["where"], []).append(item)
    for where, items in by_where.items():
        add(f"**{_rst(where)}** ({len(items)})")
        add("")
        for item in items:
            text = f"- {_rst(item['case'])}: {_literal(item['call'])}"
            if item.get("cell", DOCUMENTED) != DOCUMENTED:
                text += f" (the cell: {item['cell']}, for its other parts)"
            if item.get("warning"):
                warning = item["warning"]
                if len(warning) > 200:
                    warning = warning[:200].rsplit(" ", 1)[0] + " ..."
                text += f": {_rst(warning)}"
            add(text)
        add("")


def _render_more(data, add):
    lists = data["lists"]
    reasons = data["reasons"]

    def section(title, intro, items, line):
        add(title)
        add("-" * len(title))
        add("")
        if intro:
            add(intro)
            add("")
        if not items:
            add("None.")
        for item in items:
            add("- " + line(item))
        add("")

    section(
        "Refusals whose alternative does not work here",
        "The first alternative a refusal names (another ``method=``, or "
        "another bound method), looked up among this fit's own calls: "
        "these gave no finite bound on the same fit.",
        lists["alternative_fails"],
        lambda i: f"{_rst(i['case'])}: {_rst(i['function'])} "
        f"``method='{i['kind']}'`` names {_literal(i['alternative'])}",
    )
    section(
        "Alternatives not checked",
        "The alternative a refusal names is not a call the matrix makes "
        "(a method with arguments it does not make, or not a bound), so "
        "whether it works on this fit is not known here.",
        lists["alternative_unchecked"],
        lambda i: f"{_rst(i['case'])}: {_rst(i['function'])} "
        f"``method='{i['kind']}'`` names {_literal(i['alternative'])}",
    )
    section(
        "For the maintainer's ruling",
        "Refused by design, and the decision it cites records the "
        "refusal's wording, not that the kind cannot be built.",
        lists["needs_ruling"],
        lambda i: f"{i['model_class']}, ``method='{i['kind']}'`` on "
        f"{_rst(', '.join(i['functions']))}: {_rst(i['why'])}. Cases: "
        f"{_rst(_cases_text(i['cases']))}.",
    )
    section(
        "Bound methods the registry does not declare",
        "Found on the fitted model by name (``*_cb``, ``*_cri``, ``cb``, "
        "``band``, ``rmst``, ``rmtl``, ``cri``) and called with arguments "
        "made from their signatures; their cells are in the tables above "
        "and the totals. By case, the states of each method's cells.",
        lists["undeclared"],
        lambda i: f"{_rst(i['case'])}: ``{i['function']}`` ("
        + ", ".join(f"{k} {v}" for k, v in i["states"].items())
        + ")",
    )
    grouped: OrderedDict[tuple, list] = OrderedDict()
    for item in sorted(
        lists["not_called"], key=lambda i: (i["function"], i["why"])
    ):
        grouped.setdefault((item["function"], item["why"]), []).append(
            item["case"]
        )
    section(
        "Not called",
        "Public methods of a fit that take a level or are named like a "
        "bound, that the matrix does not call, and why: a method the "
        "conformance suite leaves out of its sweep (its reason, from "
        "``test_options.NOT_SWEPT``), or a bound method whose arguments "
        "the matrix does not make. By method and reason, with the cases.",
        list(grouped.items()),
        lambda i: f"``{i[0][0]}`` ({len(i[1])} cases: "
        f"{_rst(_cases_text(i[1], 4))}): {_rst(i[0][1])}",
    )
    section(
        "Finished when timed alone",
        "Calls still running at the limit during the collection that "
        "finished when called again alone, and how long they took; their "
        "cells show what they returned.",
        lists["finished_alone"],
        lambda i: f"{_rst(i['case'])}: {_rst(i['function'])} "
        f"``{i['kind']}``: {i['seconds']:.0f} s, {i['state']}",
    )
    section(
        "Bootstraps called again with more replicates",
        "A resampled kind that gave no finite number at "
        f"{data['settings']['n_boot']} replicates, called again at "
        f"{data['settings']['n_boot_recalled']}; its cell shows the "
        "second call.",
        lists["recalled"],
        lambda i: f"{_rst(i['case'])}: {_rst(i['function'])} "
        f"``{i['kind']}`` at n_boot = {i['n_boot']}: {i['state']}",
    )
    del reasons
    if has_checks(data):
        _render_checks(data, add)


def _render_checks(data, add):
    """The cells a user can check themselves (``coverage_check``)."""
    title = "What a user can check"
    add(title)
    add("-" * len(title))
    add("")
    add(
        "Offered cells whose coverage a user can measure on their own fit "
        "with ``coverage_check`` (:doc:`Coverage`, \"Checking a bound's "
        "coverage yourself\"): it simulates data sets of the fit's design "
        "from the fit, refits each and counts the bounds that hold the "
        "fit's value. By model class, the offered cells, those it can "
        "check, and why it cannot check the others (with the cases). A "
        "mark is per bound function and kind, as the matrix's rows are: "
        "the check itself may still refuse a particular parameter or time "
        "with the bound's own message (a Wald bound on an Exponential "
        "offset's ``gamma``, say), as the bound does on the fit."
    )
    add("")
    for cls, entry in sorted(check_view(data).items()):
        add(
            f"- {_rst(cls)}: {entry['checkable']} of {entry['offered']} "
            "offered cells"
        )
        for why, names in entry["reasons"].items():
            add(f"  - {_rst(why)} ({_rst(_cases_text(names, 4))})")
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
    _check_package()
    workers = {
        "_worker": lambda a: probe_case(a[0], a[1], float(a[2])),
        "_extras": lambda a: extras_case(a[0], a[1], float(a[2])),
        "_recheck": lambda a: recheck_case(
            a[0], a[1], float(a[2]), json.loads(a[3])
        ),
        "_recall": lambda a: recall_case(
            a[0], a[1], float(a[2]), json.loads(a[3])
        ),
        "_retime": lambda a: retime_one(a[0], a[1], float(a[2]), a[3]),
    }
    if argv and argv[0] in workers:
        workers[argv[0]](argv[1:])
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
    cache = str(ROOT / "build" / "bounds_matrix")

    def calling(name, text):
        p = sub.add_parser(name, help=text)
        p.add_argument("--cache", default=cache)
        p.add_argument("--jobs", type=int, default=1)
        p.add_argument("--timeout", type=float, default=TIMEOUT)
        p.add_argument("--only", default="", help="a regex of case names")
        p.add_argument(
            "--case",
            action="append",
            help="a registry case by its exact name (again for more); "
            "with collect, the case is collected again from the start",
        )
        return p

    calling("collect", "call every declared bound (an hour or more)")
    calling("extras", "call every undeclared bound method of each fit")
    calling(
        "recheck",
        "call again, at two other levels, the kinds whose "
        "bounds equalled the default's",
    )
    calling(
        "recall",
        "call again, at the registry's n_boot, the "
        "bootstraps that gave NaN at 5 replicates",
    )
    t = calling(
        "retime",
        "time each call still running at the limit "
        "alone, up to --cap seconds (hold the machine)",
    )
    t.add_argument("--cap", type=float, default=300.0)
    b = sub.add_parser("build", help="classify the calls; write the JSON")
    b.add_argument("--cache", default=cache)
    b.add_argument("--timeout", type=float, default=TIMEOUT)
    b.add_argument(
        "--commit",
        default="",
        help="the dev commit the data are given as of (default: HEAD, "
        "which on a branch is not dev's)",
    )
    b.add_argument("--date", default="", help="the date of the calls")
    b.add_argument(
        "--into",
        action="store_true",
        help="put the cache's cases into the committed data and leave its "
        "other cases, commit and date as they are (without it, a case "
        "missing from the cache is dropped)",
    )
    sub.add_parser("render", help="write the page from the JSON")
    sub.add_parser(
        "annotate",
        help="mark in the JSON the offered cells a user can check with "
        "coverage_check (fits the fixtures of the classes with the "
        "check; no calls), "
        "and render",
    )
    sub.add_parser(
        "survey", help="print the survey's view (a row a model class)"
    )
    args = parser.parse_args(argv)
    if args.check:
        return check()
    if args.step == "collect":
        collect(args)
    elif args.step == "extras":
        collect(args, worker="_extras", marker="extras_done")
    elif args.step == "recheck":
        recheck(args)
    elif args.step == "recall":
        recall(args)
    elif args.step == "retime":
        retime(args)
    elif args.step == "build":
        build(args)
        PAGE_PATH.write_text(render(json.loads(JSON_PATH.read_text())))
    elif args.step == "render":
        PAGE_PATH.write_text(render(json.loads(JSON_PATH.read_text())))
    elif args.step == "annotate":
        annotate(JSON_PATH)
        PAGE_PATH.write_text(render(json.loads(JSON_PATH.read_text())))
    elif args.step == "survey":
        data = json.loads(JSON_PATH.read_text())
        print(json.dumps(survey_view(data), indent=1))
    else:
        parser.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())

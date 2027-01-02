#!/usr/bin/env python3
"""The coverage map of the documentation (``docs/Coverage Map.rst``):
which bounds the conformance registry declares have a calibration study
of their coverage, and which do not.

It joins three things, and fits nothing:

- **the declared bounds**: every (case, bound method, function, method)
  of the conformance registry, those its sweeps call and those
  ``registry_bound_methods.py`` says are offered besides;
- **the studies**: what each calibration study says it covers, in its
  ``COVERS`` (``surpyval/tests/calibration/_covers.py``);
- **the exemptions**: ``surpyval/tests/calibration/
  coverage_exemptions.json``, every declared bound with no study. ``"no
  study yet"`` is a gap; ``"same bound"`` names the studied bound that
  this one is, transformed end for end.

Steps::

    python scripts/coverage_map.py            # write the page
    python scripts/coverage_map.py exempt     # write the exemptions again
    python scripts/coverage_map.py --check    # fail if the page is stale

``exempt`` drops the entries a study now covers or the registry no longer
declares, and adds the declared bounds with no study, printing them: each
is a bound whose coverage nobody has measured. The test
(``surpyval/tests/test_coverage_map.py``) never adds an entry.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
from collections import Counter, OrderedDict, defaultdict
from functools import lru_cache
from importlib import import_module
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PAGE_PATH = ROOT / "docs" / "Coverage Map.rst"
EXEMPT_PATH = (
    ROOT / "surpyval" / "tests" / "calibration" / "coverage_exemptions.json"
)
NO_STUDY, SAME = "no study yet", "same bound"

#: The columns of the page: each kind of bound with its ``method=``.
COLUMNS = OrderedDict(
    [
        ("Wald", ("wald",)),
        ("Likelihood ratio", ("lr",)),
        ("Exact", ("exact", "pivotal", "jeffreys")),
        ("Guaranteed", ("guaranteed",)),
        ("Bootstrap", ("bootstrap", "parametric_bootstrap")),
        ("BCa", ("bca",)),
        ("Credible", ("credible",)),
        ("Band", ("hall-wellner", "nair")),
        ("Only one", ("default",)),
    ]
)
COLUMN_OF = {m: c for c, methods in COLUMNS.items() for m in methods}

_CENSORED = (
    "the registry's case is censored, and the exact bound is for complete "
    "data"
)
_BESIDE = "the model offers it; the registry does not declare it"
#: The studies' bounds that the registry does not declare: ``(case, bound
#: method or None for any, method)`` with why. Any other declaration that
#: names no declared bound is a mistake, and fails.
UNDECLARED = {
    ("Rayleigh", None, "exact"): _CENSORED,
    ("Normal", None, "exact"): _CENSORED,
    ("Poisson", None, "exact"): _CENSORED,
    ("Turnbull", "cb", "lr"): (
        "the bound is for current-status data, which the registry's case "
        "is not"
    ),
    ("Beta4", None, "wald"): (
        "the registry's fit of the case is on the edge of its range, where "
        "it has no Wald bounds"
    ),
    ("AalenAdditive", "cumulative_coefficients_cb", "wald"): _BESIDE,
    ("CoxAalen", "cumulative_coefficients_cb", "wald"): _BESIDE,
    ("CoxMixedEffects", "variance_cb", "default"): _BESIDE,
    ("WeibullPromotionTimeCure[bayes]", "cure_cri", "credible"): _BESIDE,
    ("WeibullZeroInflated[bayes]", "doa_cri", "credible"): _BESIDE,
}


# ---------------------------------------------------------------------------
# The declared bounds
# ---------------------------------------------------------------------------
def _default_method(function, name):
    """What a bound method gives without ``method=``."""
    parameters = inspect.signature(function).parameters
    if "method" in parameters:
        return parameters["method"].default or "wald"
    return "credible" if name.endswith("cri") else "default"


@lru_cache(maxsize=1)
def declared():
    """Every bound the registry declares, ``(case, bound method, function,
    method)``, with the ``Bound``\\ s that sweep it (none for one that is
    offered and not swept), in the registry's order."""
    from surpyval.tests.conformance import test_options
    from surpyval.tests.conformance.registry import CASES
    from surpyval.tests.conformance.registry_bound_methods import also_offered

    out: dict = {}
    for case in CASES:
        module, _, name = case.model_class.rpartition(".")
        cls = getattr(import_module(module), name)
        for spec in case.bounds:
            default = _default_method(getattr(cls, spec.method), spec.method)
            targets = (
                [f for f, _ in test_options._functions(case, spec)]
                if spec.kind == "function"
                else [None]
            )
            swept = str(spec.kwargs.get("method") or default)
            for target in dict.fromkeys(targets):
                key = (case.name, spec.method, target, swept)
                out.setdefault(key, []).append(spec)
                for kind in also_offered(case, spec.method):
                    out.setdefault((*key[:3], kind), [])
    return out


def _case_class():
    from surpyval.tests.conformance.registry import CASES

    return {c.name: c.model_class.rpartition(".")[2] for c in CASES}


@lru_cache(maxsize=1)
def studies():
    """The bounds the studies declare: see ``declared_studies``."""
    from surpyval.tests.calibration._covers import declared_studies

    return declared_studies()


def undeclared_reason(key):
    """Why a study's bound is not a declared one, or ``None``."""
    case, function, _, method = key
    return UNDECLARED.get((case, function, method)) or UNDECLARED.get(
        (case, None, method)
    )


def checked_same(key, other):
    """Whether the conformance suite checks that the bound ``key`` is the
    bound ``other`` transformed: ``ff`` is ``1 - sf`` and ``Hf`` is
    ``-log(sf)``, end for end
    (``test_ff_and_Hf_bounds_are_the_sf_bounds_transformed``). A
    percentile of ``-log(sf)`` falls between two draws, so it is only
    nearly the transformed one: no bootstrap's or credible interval's
    ``Hf`` is claimed."""
    from surpyval.tests.conformance import test_options as T
    from surpyval.tests.conformance.registry import CASE_BY_NAME

    if (key[0], key[1], key[3]) != (other[0], other[1], other[3]):
        return False
    case = CASE_BY_NAME[key[0]]
    if any(k.startswith("cb_transform") for k in (*case.exclude, *case.xfail)):
        return False
    asked = {key[2], other[2]}
    if not asked <= {"sf", "ff", "Hf"} or len(asked) < 2:
        return False
    if "Hf" in asked and key[3] not in (
        "wald",
        "lr",
        "exact",
        "pivotal",
        "guaranteed",
    ):
        return False
    return any(
        T._transforms(case, spec) and asked <= set(spec.on)
        for spec in declared()[key]
    )


# ---------------------------------------------------------------------------
# The exemptions
# ---------------------------------------------------------------------------
def _name(function, target):
    return function if target is None else f"{function}:{target}"


def _split(name):
    function, _, target = name.partition(":")
    return function, target or None


def exemptions(path=None):
    """The committed list: ``{key: (reason, the studied bound or None)}``."""
    data = json.loads((path or EXEMPT_PATH).read_text())
    out = {}
    for case, bounds in data[NO_STUDY].items():
        for name, methods in bounds.items():
            for method in methods.split():
                key = (case, *_split(name), method)
                assert key not in out, f"listed twice: {key}"
                out[key] = (NO_STUDY, None)
    for case, bounds in data[SAME].items():
        for name, methods in bounds.items():
            for method, other in methods.items():
                key = (case, *_split(name), method)
                assert key not in out, f"listed twice: {key}"
                out[key] = (SAME, (case, *_split(other), method))
    return out


def wanted_exemptions():
    """The list as the registry and the studies give it today."""
    done = studies()
    out = {}
    for key in declared():
        if key in done:
            continue
        case, function, target, method = key
        others = [(case, function, t, method) for t in ("sf", "ff", "Hf")]
        same = [o for o in others if o in done and checked_same(key, o)]
        out[key] = (SAME, same[0]) if same else (NO_STUDY, None)
    return out


def dump_exemptions(entries):
    gaps: dict = {}
    same: dict = {}
    for (case, function, target, method), (why, other) in entries.items():
        name = _name(function, target)
        if why == NO_STUDY:
            gaps.setdefault(case, {}).setdefault(name, []).append(method)
        else:
            same.setdefault(case, {}).setdefault(name, {})[method] = _name(
                *other[1:3]
            )
    data = {
        "about": (
            "The bounds the conformance registry declares that have no "
            "calibration study of their coverage, written by python "
            "scripts/coverage_map.py exempt. 'no study yet': a gap. 'same "
            "bound': the named bound of the same case and method, which has "
            "a study, transformed end for end (docs/Contributing.rst, The "
            "coverage map)."
        ),
        NO_STUDY: {
            case: {name: " ".join(m) for name, m in bounds.items()}
            for case, bounds in gaps.items()
        },
        SAME: same,
    }
    return json.dumps(data, indent=1) + "\n"


def exempt():
    old = exemptions() if EXEMPT_PATH.exists() else {}
    new = wanted_exemptions()
    EXEMPT_PATH.write_text(dump_exemptions(new))
    added = [k for k, v in new.items() if v[0] == NO_STUDY and k not in old]
    print(f"{len(new)} exemptions; {len(set(old) - set(new))} dropped")
    if old and added:
        print(f"New, with no study of their coverage ({len(added)}):")
        for case, function, target, method in added:
            print(f"  {case}: {_name(function, target)} {method}")


# ---------------------------------------------------------------------------
# The page
# ---------------------------------------------------------------------------
def _table(add, header, rows, widths=None):
    add(".. list-table::")
    add("   :header-rows: 1")
    if widths:
        add("   :widths: " + " ".join(str(w) for w in widths))
    add("")
    for row in [header, *rows]:
        for i, cell in enumerate(row):
            add(f"   {'* -' if i == 0 else '  -'} {cell}".rstrip())
    add("")


def _heading(add, text, mark):
    add(text)
    add(mark * len(text))
    add("")


def _count(done, total):
    return f"{done} of {total}" if total else ""


def _totals(add, title, groups, state):
    """One row a group: how many declared, studied, the same, missing."""
    rows = []
    every: Counter = Counter()
    for name, keys in groups.items():
        c = Counter(state[k] for k in keys)
        every += c
        rows.append(
            [name, len(keys), c["study"], c[SAME], c[NO_STUDY] or "none"]
        )
    rows.append(
        ["**All**", sum(every.values()), every["study"], every[SAME]]
        + [every[NO_STUDY]]
    )
    _table(
        add,
        [title, "Declared", "With a study", "The same as one", "No study yet"],
        rows,
    )


def render():
    sys.path.insert(0, str(ROOT / "scripts"))
    try:
        import bounds_matrix as matrix
    finally:
        sys.path.pop(0)

    cls = _case_class()
    done, listed, bounds = studies(), exemptions(), declared()
    state = {
        k: "study" if k in done else listed.get(k, (NO_STUDY,))[0]
        for k in bounds
    }
    family = {k: matrix.FAMILY.get(cls[k[0]], "other") for k in bounds}
    seen = {(cls[k[0]], k[1], k[3]) for k in done}
    gaps = [k for k in bounds if state[k] == NO_STUDY]
    alike = sum((cls[k[0]], k[1], k[3]) in seen for k in gaps)
    lines: list[str] = []
    add = lines.append
    add(".. This page is written by scripts/coverage_map.py; do not edit it")
    add("   by hand.")
    add("")
    _heading(add, "Coverage Map", "=")
    add(
        "Which of the bounds SurPyval offers have a study of their coverage: "
        "one that draws many samples from a known truth and counts how often "
        "the bound holds it. :doc:`Coverage` has the results of the studies, "
        ":doc:`Bounds Matrix` which bounds each model offers, and "
        ":doc:`Trusting a Bound` how to check one on your own data."
    )
    add("")
    add(
        "A *bound* here is one model of the conformance suite, one bound "
        "method, one function and one ``method=``: the Wald bound of a "
        "Weibull's ``cb(on='sf')`` is one. A *study* covers what it "
        "declares, on the models and the sample sizes it draws and not on "
        "every one; a few check part of a bound (some of the parameters), "
        "which the list of studies says. *The same as one* is a bound that "
        "is a studied one transformed, end for end: ``ff`` is one less "
        "``sf`` and ``Hf`` is minus its log, so their bounds hold the truth "
        "exactly when that of ``sf`` does, which the conformance suite "
        "checks case by case. "
        "*No study yet* does not say that a bound is wrong; what is "
        f"missing is the measurement. For {alike:,} of the {len(gaps):,} a "
        "study covers the same bound method and ``method=`` on another "
        "model of the class."
    )
    add("")
    _heading(add, "Totals", "-")
    by_method: OrderedDict = OrderedDict((c, []) for c in COLUMNS)
    by_family: OrderedDict = OrderedDict((f, []) for f in matrix.FAMILIES)
    for key in bounds:
        by_method[COLUMN_OF[key[3]]].append(key)
        by_family[family[key]].append(key)
    _totals(
        add, "Kind of bound", {k: v for k, v in by_method.items() if v}, state
    )
    _totals(add, "Models", {k: v for k, v in by_family.items() if v}, state)
    add(
        "*Exact* gathers ``exact``, ``pivotal`` and ``jeffreys``; "
        "*bootstrap* the case and the parametric bootstrap; *band* the "
        "simultaneous bands; *only one* the bound methods that take no "
        "``method=``."
    )
    add("")
    _heading(add, "By model", "-")
    add(
        "For each class of model and each of its bounds, how many of the "
        "declared bounds have a study or are the same as one that has: a "
        "class has as many as the conformance suite has models of it "
        "(in brackets). A blank is a kind the bound does not have."
    )
    add("")
    for name, keys in by_family.items():
        if not keys:
            continue
        _heading(add, name[0].upper() + name[1:], "~")
        cells: dict = defaultdict(lambda: defaultdict(Counter))
        for k in keys:
            where = cells[(cls[k[0]], k[1], k[2])][COLUMN_OF[k[3]]]
            where[state[k] != NO_STUDY] += 1
        columns = [
            c for c in COLUMNS if any(c in row for row in cells.values())
        ]
        models = Counter(cls[c] for c in {k[0] for k in keys})
        # the functions of a method that have the same counts, on one row
        joined: OrderedDict = OrderedDict()
        for model, function, target in sorted(
            cells, key=lambda r: (r[0], r[1], r[2] or "")
        ):
            row = cells[(model, function, target)]
            counts = tuple(
                _count(row[c][True], sum(row[c].values())) for c in columns
            )
            joined.setdefault((model, function, counts), []).append(target)
        rows, last = [], None
        for (model, function, counts), targets in joined.items():
            label = f"``{model}`` ({models[model]})" if model != last else ""
            last = model
            on = ", ".join(t for t in targets if t)
            rows.append(
                [label, f"``{function}``" + (f": {on}" if on else "")]
                + list(counts)
            )
        _table(add, ["Model", "Bound", *columns], rows)
    _heading(add, "The studies", "-")
    add(
        "What each study declares, by its file in "
        "``surpyval/tests/calibration``: the model of the conformance "
        "suite, the bounds and their ``method=``."
    )
    add("")
    by_study: OrderedDict = OrderedDict()
    for key, found in done.items():
        for module, study in found:
            line = (key[0], study.method, study.part)
            by_study.setdefault(module, OrderedDict()).setdefault(
                line, []
            ).append(_name(*key[1:3]))
    for module in sorted(by_study):
        add(f"``{module}``")
        for (case, method, part), names in by_study[module].items():
            text = ", ".join(f"``{n}``" for n in dict.fromkeys(names))
            add(
                f"   - {matrix._rst(case)}: {text} ({method})"
                + (f"; {matrix._rst(part)}" if part else "")
            )
        add("")
    _heading(add, "Studied, and not in the count", "-")
    add(
        "Bounds with a study that the conformance registry does not declare, "
        "so that the tables above leave out:"
    )
    add("")
    outside: OrderedDict = OrderedDict()
    for key in done:
        if key not in bounds:
            outside.setdefault(
                (key[0], key[3], undeclared_reason(key)), []
            ).append(_name(*key[1:3]))
    for (case, method, why), names in outside.items():
        text = ", ".join(f"``{n}``" for n in names)
        add(f"- {matrix._rst(case)}: {text} ({method}): {why}.")
    add("")
    _heading(add, "No study yet", "-")
    add(
        "The bounds themselves, one line a model and function, are listed in "
        "``surpyval/tests/calibration/coverage_exemptions.json``. A bound "
        "that is declared, has no study and is not on that list fails the "
        "tests, so a new one is always written down."
    )
    return "\n".join(lines) + "\n"


def check():
    have = PAGE_PATH.read_text() if PAGE_PATH.exists() else ""
    if have != render():
        print(
            f"{PAGE_PATH.name} is stale; run python scripts/coverage_map.py",
            file=sys.stderr,
        )
        return 1
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="The coverage map (docs/Coverage Map.rst)."
    )
    parser.add_argument(
        "step", nargs="?", choices=("render", "exempt"), default="render"
    )
    parser.add_argument(
        "--check", action="store_true", help="fail when the page is stale"
    )
    args = parser.parse_args(argv)
    if args.check:
        return check()
    if args.step == "exempt":
        exempt()
    else:
        PAGE_PATH.write_text(render())
    return 0


if __name__ == "__main__":
    sys.exit(main())

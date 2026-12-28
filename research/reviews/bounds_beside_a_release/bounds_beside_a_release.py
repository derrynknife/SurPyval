"""The bounds and seeded draws of models saved by one release, beside another
version of the package. See README.md for how to run it.

    save DIR PART PARTS          the old version writes each case's model
    run DIR old|new PART PARTS   its bounds and draws, from the saved model
    fits DIR old|new PART PARTS  the calls that the saved model refused in the
                                 old version, on a version's own fit
    compare DIR saved|fits       what differs
"""

import collections
import glob
import inspect
import json
import os
import pickle
import re
import signal
import sys
import time
import warnings
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.getcwd())

#: The seconds of one call, by the kind of bound, and those that a case may
#: spend on a kind before the rest of it is skipped.
CALL = {"boot": 40, "draw": 30, "load": 120}
CASE = {"lr": 60, "boot": 60}
#: The cases whose bootstrap bounds are asked for.
BOOTSTRAPPED = (
    "Weibull LogNormal Gamma Normal Exponential KaplanMeier NelsonAalen "
    "FlemingHarrington Turnbull WeibullPH LogNormalAFT CoxPH CompetingRisks "
    "CrowAMSAA MixtureModel"
).split()


class Late(BaseException):
    """A call ran out of its time (no Exception, which a search catches)."""


def ring(*_):
    raise Late


def takes(function, name):
    try:
        return name in inspect.signature(function).parameters
    except (TypeError, ValueError):
        return False


def path_of(folder, name):
    name = "".join(ch if ch.isalnum() else "_" for ch in name)
    return os.path.join(folder, "models", name + ".json")


def save(folder, part, parts):
    from surpyval.tests.conformance.registry import CASES

    os.makedirs(os.path.join(folder, "models"), exist_ok=True)
    for case in CASES[part::parts]:
        with warnings.catch_warnings(), np.errstate(all="ignore"):
            warnings.simplefilter("ignore")
            signal.alarm(CALL["load"])
            try:
                model = case.fit(case.data())
                more = takes(model.to_dict, "with_data")
                saved = model.to_dict(**({"with_data": True} if more else {}))
                with open(path_of(folder, case.name), "w") as f:
                    json.dump(saved, f)
            except (Exception, Late) as e:
                print("NOT SAVED", case.name, type(e).__name__, str(e)[:120])
            finally:
                signal.alarm(0)


def ask(function, limit):
    """``(state, value or message, warnings, seconds)`` of one call."""
    begun = time.perf_counter()
    with warnings.catch_warnings(record=True) as said:
        with np.errstate(all="ignore"):
            warnings.simplefilter("always")
            signal.setitimer(signal.ITIMER_REAL, limit)
            try:
                found = ("ok", np.asarray(function(), float))
            except Late:
                found = ("late", None)
            except Exception as e:
                found = ("error", f"{type(e).__name__}: {e}")
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0)
    words = sorted({f"{w.category.__name__}: {w.message}" for w in said})
    return found + (words, time.perf_counter() - begun)


def sweep(options, case, spec, model, kind):
    """``(label, kind, call)`` of one declared bound."""
    both = spec.sides and kind in ("default", "wald")
    for side in ("two-sided", "lower") if both else ("two-sided",):

        def whole(name=None, event=None, side=side):
            return options._call(
                case, spec, model, side, 0.05, name, event, None
            )

        if spec.kind == "function":
            for name, event in options._functions(case, spec):
                shown = name if event is None else f"{name}[{event}]"
                yield (
                    (spec.name, shown, side),
                    kind,
                    lambda n=name, e=event, w=whole: w(n, e),
                )
        elif spec.kind == "param":
            how = str(spec.kwargs.get("method")).lower()
            given = {**spec.kwargs, spec.level: 0.05}
            if spec.sides:
                given["bound"] = side
            for name in options._parameters(model)[0]:
                if how in options._NOT_BY.get(
                    (type(model).__name__, name), ()
                ):
                    continue
                yield (
                    (spec.name, name, side),
                    kind,
                    lambda n=name, g=given: getattr(model, spec.method)(
                        n, **g
                    ),
                )
        else:
            yield (spec.name, spec.kind, side), kind, whole


def calls(options, case, model):
    """Every bound that the registry declares for the case, then the other
    kinds of each bound method, at two of the case's times."""
    from surpyval import StepSchedule
    from surpyval.tests.conformance.registry_bound_methods import also_offered

    asked = set()
    resampled = ("bootstrap", "bca")
    declared = [spec for spec in case.bounds if not spec.nightly]
    for spec in declared:
        how = str(spec.kwargs.get("method", "default")).lower()
        boot = "n_boot" in str(spec.kwargs) or how in resampled
        yield from sweep(options, case, spec, model, "boot" if boot else how)
        asked.add((spec.method, how))
    done = set()
    for spec in declared:
        method = getattr(model, spec.method, None)
        if spec.method in done or not takes(method, "method"):
            continue
        done.add(spec.method)
        for how in (*also_offered(case, spec.method), "wald", "lr"):
            if (spec.method, how) in asked or how == "parametric_bootstrap":
                continue
            asked.add((spec.method, how))
            own = ("method", "n_boot", "random_state")
            given = {k: v for k, v in spec.kwargs.items() if k not in own}
            given["method"] = how
            if how in resampled:
                given.update(n_boot=50, random_state=1)
            query = spec.query
            timed = spec.kind == "function" and spec.point != "qf"
            if not query and timed and np.ndim(case.x) == 1:
                query = tuple(np.asarray(case.x, float)[[1, -2]])
            other = replace(
                spec, kwargs=given, query=query, label=f"{spec.name}+{how}"
            )
            kind = "boot" if how in resampled else how
            yield from sweep(options, case, other, model, kind)
    paired = case.Z is not None and case.z_style == "paired"
    if hasattr(model, "cb_tvc") and paired:
        x, Z = np.asarray(case.x, float), np.asarray(case.Z, float)
        middle = max(float(np.median(x)), 1e-3)
        for how in ("wald", "lr"):
            for on in ("sf", "ff", "Hf"):

                def along(how=how, on=on):
                    steps = StepSchedule(
                        [0.0, middle, np.inf], np.vstack([Z[0], Z[-1]])
                    )
                    given = dict(on=on, method=how, **case.call_kwargs)
                    return model.cb_tvc(x[[1, -2]], steps, **given)

                yield (f"cb_tvc+{how}", on, "two-sided"), how, along


def read(folder, what, version):
    """``{case: {call: (kind, state, value, warnings, seconds)}}``."""
    found = {}
    for name in glob.glob(os.path.join(folder, f"{what}_{version}_*.pkl")):
        with open(name, "rb") as f:
            while True:
                try:
                    case, results = pickle.load(f)
                except EOFError:
                    break
                found[case] = results
    return found


def run(folder, version, part, parts, what="saved"):
    import surpyval
    from surpyval.tests.conformance import test_options as options
    from surpyval.tests.conformance.registry import CASES, flat

    print(surpyval.__file__, what, version, part, parts, flush=True)
    refused = {}
    if what == "fits":
        for name, results in read(folder, "saved", "old").items():
            refused[name] = {k for k, v in results.items() if v[1] == "error"}
    out = os.path.join(folder, f"{what}_{version}_{part}.pkl")
    with open(out, "wb") as f:
        for case in CASES[part::parts]:
            saved = path_of(folder, case.name)
            if not os.path.exists(saved):
                continue
            held = []

            def load():
                if what == "fits":
                    held.append(case.fit(case.data()))
                else:
                    with open(saved) as g:
                        held.append(surpyval.from_dict(json.load(g)))
                return 0.0

            loaded = ("load",) + ask(load, CALL["load"])
            results = {("load", "", ""): loaded}
            spent = collections.Counter()
            todo = calls(options, case, held[0]) if held else ()
            for label, kind, call in todo:
                if label in results:
                    continue
                if kind == "boot" and case.name not in BOOTSTRAPPED:
                    continue
                if what == "fits" and label not in refused.get(case.name, ()):
                    continue
                if spent[kind] > CASE.get(kind, 90):
                    results[label] = (kind, "skipped", None, [], 0.0)
                    continue
                got = ask(call, CALL.get(kind, 20))
                results[label] = (kind,) + got
                spent[kind] += got[-1]
            draws = held and what == "saved" and case.draw is not None
            if draws and "Forest" not in case.name:
                for seed in (7, 1) if case.explicit_seed else (None,):

                    def draw(seed=seed):
                        np.random.seed(5)
                        return np.ravel(flat(case.draw(held[0], seed)))

                    results["draw", str(seed), ""] = ("draw",) + ask(
                        draw, CALL["draw"]
                    )
            pickle.dump((case.name, results), f)
            f.flush()


def words(text):
    """A message without its numbers."""
    return re.sub(r"[-+]?\d[\d.e+-]*", "#", text)


def compare(folder, what):
    old, new = read(folder, what, "old"), read(folder, what, "new")
    print(len(old), "cases by the old version,", len(new), "by the new")
    count, lists = collections.Counter(), collections.defaultdict(list)
    for name in sorted(set(old) & set(new)):
        for call in sorted(set(old[name]) | set(new[name]), key=str):
            a, b = old[name].get(call), new[name].get(call)
            if a is None or b is None:
                lists["ASKED OF ONE ONLY"].append((name, call))
                continue
            count[a[0], a[1], b[1]] += 1
            states = {a[1], b[1]}
            if states & {"late", "skipped"}:
                if len(states) > 1:
                    times = round(a[4], 1), round(b[4], 1)
                    lists["OUT OF TIME IN ONE"].append((name, call, *times))
                continue
            before, after = ({words(w) for w in r[3]} for r in (a, b))
            if before - after:
                lists["WARNING WENT"].append((name, call, before - after))
            if after - before:
                lists["WARNING CAME"].append((name, call, after - before))
            if len(states) > 1:
                shown = str(a[2])[:200], str(b[2])[:200]
                lists["ERROR IN ONE"].append((name, call, *shown))
                continue
            if a[1] == "error":
                if words(a[2]) != words(b[2]):
                    lists["ANOTHER REFUSAL"].append((name, call, a[2], b[2]))
                continue
            x, y = a[2], b[2]
            if x.shape != y.shape:
                lists["SHAPE"].append((name, call, x.shape, y.shape))
                continue
            both = np.isfinite(x) & np.isfinite(y)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            if np.any(~both & ~same):
                lists["NAN OR INF IN ONE"].append((name, call, x, y))
            size = np.maximum(np.abs(x[both]), np.abs(y[both]))
            off = np.abs(x[both] - y[both]) / np.maximum(size, 1e-12)
            if off.size and off.max() > (1e-4 if a[0] == "lr" else 1e-6):
                at = int(off.argmax())
                pair = float(x[both][at]), float(y[both][at])
                row = (name, call, float(off.max()), *pair)
                lists[f"DIFFERS ({a[0]})"].append(row)
    for key, number in sorted(count.items()):
        print(number, *key)
    for title, rows in lists.items():
        print(f"\n== {title}: {len(rows)}")
        for row in rows:
            print("  ", str(row)[:500])


if __name__ == "__main__":
    signal.signal(signal.SIGALRM, ring)
    what, folder, *rest = sys.argv[1:]
    folder = os.path.abspath(folder)
    if what == "save":
        save(folder, *map(int, rest))
    elif what in ("run", "fits"):
        kind = "fits" if what == "fits" else "saved"
        run(folder, rest[0], int(rest[1]), int(rest[2]), kind)
    else:
        compare(folder, *rest)

"""The same regressions by two checkouts, for a release beside the last one.

In each checkout::

    python PATH/two_versions_regressions.py run FAMILY OUT.jsonl FIRST LAST

fits the cases FIRST to LAST of a family (a case is drawn from its family and
number alone, so it is the same data in both checkouts, and pieces can run side
by side), then::

    python two_versions_regressions.py compare NEW_DIR OLD_DIR

lists, of the files of the same names in the two directories: what the old one
returned and the new one raises, likelihoods that came out lower, warnings
lost, and fits that became slow. ``show FAMILY NUMBER`` prints a case's call.
"""

import json
import os
import signal
import sys
import time
import warnings
import zlib

import numpy as np

BASE = ("Weibull", "LogNormal", "LogLogistic", "Exponential", "Gamma")
MORE = BASE + ("Normal", "Gumbel", "Logistic", "Gompertz", "Rayleigh")
FAMILIES = (
    "PH AFT PO AH Distributional AcceleratedLife Frailty CoxFrailty CoxPH "
    "IntervalCoxPH MixtureCure PromotionTimeCure AdditiveHazards"
).split()
ROWS = "exact right right left interval mixed inspected few tied separated"
WINDOWS = ("none", "none", "late", "right window", "both", "some late")
EXTRAS = ("none", "none", "n", "w", "held", "held baseline", "center")
LIVES = (
    "Power",
    "InversePower",
    "Exponential",
    "InverseExponential",
    "Eyring",
    "InverseEyring",
    "Linear",
    "DualPower",
    "DualExponential",
    "PowerExponential",
    "GeneralLogLinear",
)
LIFE_BASES = ("Exponential", "Normal", "Weibull", "LogNormal", "Gamma")
LIMIT = 150  # seconds a fit


def case(family, number):
    """``(label, how, data)``: the fitter's names and the call's arguments."""
    rng = np.random.default_rng([zlib.crc32(family.encode()), number])
    rows = str(rng.choice(ROWS.split()))
    window = str(rng.choice(WINDOWS))
    extra = str(rng.choice(EXTRAS))
    dist = str(rng.choice(BASE if rng.random() < 0.7 else MORE))
    if family == "AcceleratedLife":
        dist = str(rng.choice(LIFE_BASES))
    # (one baseline alone: BASELINE=Gompertz in the environment, for ``run``,
    # ``show`` and ``compare`` alike)
    dist = os.environ.get("BASELINE", dist)
    cox = family in ("CoxPH", "IntervalCoxPH", "CoxFrailty", "AdditiveHazards")
    if cox:
        dist = "-"
    small = rows == "few"
    n = (
        int(rng.integers(3, 8))
        if small
        else int(rng.choice([10, 20, 50, 150]))
    )
    life = None
    p = int(rng.choice([1, 1, 2, 3]))
    kind = str(rng.choice(["groups", "continuous", "wide"]))
    if family == "AcceleratedLife":
        life = str(rng.choice(LIVES))
        p = 2 if life.startswith("Dual") or life == "PowerExponential" else 1
        if life == "GeneralLogLinear":
            p = 2
        stress = np.array([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
        if "Eyring" in life or "Exponential" in life:
            stress = np.array([[300.0, 340.0, 380.0], [1.0, 2.0, 3.0]])
        Z = np.column_stack([rng.choice(stress[j], n) for j in range(p)])
        score = 1.2 * (Z[:, 0] / stress[0].mean() - 1)
    else:
        if kind == "groups":
            Z = rng.integers(0, 2, (n, p)).astype(float)
        else:
            Z = np.round(rng.normal(size=(n, p)), 2)
        beta = rng.choice([0.0, 0.5, -1.0], p)
        score = Z @ beta
        if kind == "wide":
            Z = 300.0 + 20.0 * Z
    shape = float(rng.choice([0.8, 1.7, 4.0]))
    x = 10.0 * rng.weibull(shape, n) * np.exp(-score) + 0.02
    x = np.round(x, 3 if rng.random() < 0.7 else 1) + 0.01
    if dist in ("Normal", "Gumbel", "Logistic") and rng.random() < 0.5:
        x = np.round(x - 5.0, 3)
    c = np.zeros(n, dtype=int)
    if rows in ("right", "few", "tied"):
        c = (rng.random(n) < 0.35).astype(int)
    if rows == "left":
        c = -(rng.random(n) < 0.3).astype(int)
    if rows == "interval":
        c = np.where(rng.random(n) < 0.6, 2, rng.choice([0, 1], n))
    if rows == "mixed":
        c = rng.choice([0, 0, 0, 1, -1, 2], n)
    if rows == "inspected":
        c = rng.choice([1, -1], n)
    if rows == "tied":
        x = np.where(rng.random(n) < 0.7, 3.0, 5.0)
    if rows == "separated":
        c = np.where(Z[:, 0] > np.median(Z[:, 0]), 1, 0)
    if rng.random() < 0.2 and rows != "tied":
        x = np.round(x * 1000.0, 1)  # (other units of time)
    unit = float(np.median(np.abs(x))) + 0.01
    more = {}
    low, high = x.copy(), x.copy()
    if 2 in c:
        high = np.where(c == 2, x + np.round(unit * 0.3, 3) + 0.01, x)
        more["x"] = np.column_stack([low, high])
    else:
        more["x"] = x
    if window in ("late", "both", "some late"):
        some = 1.0 if window != "some late" else (rng.random(n) < 0.4)
        far = rng.uniform(0.1, 0.9, n)
        tl = low - far * np.where(low > 0, low, unit)
        start = 0.0 if np.min(x) > 0 else -np.inf
        more["tl"] = np.where(some > 0, tl, start)
    if window in ("right window", "both"):
        # (a unit still running is seen though it fails past its window)
        more["tr"] = np.round(high + rng.uniform(0.2, 2.0, n) * unit, 3)
        if rng.random() < 0.4:
            more["tr"] = np.full(n, np.max(high) + 0.2 * unit)
    if extra == "n":
        more["n"] = rng.integers(1, 5, n)
    if extra == "w":
        more["w"] = np.round(rng.uniform(0.2, 3.0, n), 2)
    if extra == "center" and family != "AcceleratedLife":
        more["center"] = True
    if extra.startswith("held"):
        more["held"] = extra
    if rng.random() < 0.12:
        more["penalizer"] = float(rng.choice([0.01, 0.5]))
        more["l1_ratio"] = float(rng.choice([0.0, 0.0, 1.0]))
    if "Frailty" in family:
        more["groups"] = rng.integers(0, max(2, n // 4), n)
        more["family"] = str(rng.choice(["gamma", "gamma", "lognormal"]))
        if family == "CoxFrailty" and more["family"] == "lognormal":
            more["family"] = "gaussian" if rng.random() < 0.5 else "gamma"
    if family == "CoxPH":
        more["tie_method"] = str(rng.choice(["efron", "breslow", "exact"]))
        if rng.random() < 0.15:
            more["strata"] = rng.integers(0, 2, n)
        if rng.random() < 0.1:
            more["firth"] = True
    if cox and family != "CoxPH":
        more.pop("center", None) if family == "AdditiveHazards" else None
    parts = [family, dist, life or "", rows, window, extra, kind, f"n={n}"]
    label = " ".join(q for q in parts if q)
    return label, (dist, life), {**more, "Z": Z, "c": c}


def fitter(s, family, how, more):
    dist, life = how
    if family in ("PH", "AFT", "PO", "AH", "Distributional"):
        return getattr(s, family)(getattr(s, dist))
    if family in ("MixtureCure", "PromotionTimeCure"):
        return getattr(s, family)(getattr(s, dist))
    if family == "AcceleratedLife":
        return s.AcceleratedLife(
            getattr(s, dist), getattr(s.life_models, life)
        )
    if family == "Frailty":
        return s.Frailty(getattr(s, dist), family=more.pop("family"))
    return getattr(s, family)


def arguments(s, family, how, data):
    """The fitter and its arguments: only those that it takes."""
    import inspect

    more = dict(data)
    fit = fitter(s, family, how, more).fit
    held = more.pop("held", None)
    if held == "held baseline" and how[0] != "-":
        names = list(getattr(s, how[0]).param_map)
        more["fixed"] = {names[-1]: 1.5}
    elif held is not None and family in ("PH", "AFT", "PO", "AH"):
        more["fixed"] = {"coef_0": 0.3}
    takes = inspect.signature(fit).parameters
    left = sorted(k for k in more if k not in takes)
    return fit, {k: v for k, v in more.items() if k in takes}, left


class TooLong(BaseException):
    pass


def stop(*_):
    raise TooLong


def one(s, family, number):
    label, how, data = case(family, number)
    out = {"number": number, "label": label}
    begun = time.perf_counter()
    with warnings.catch_warnings(record=True) as said:
        warnings.simplefilter("always")
        signal.alarm(LIMIT)
        try:
            fit, more, left = arguments(s, family, how, data)
            out["left"] = left
            begun = time.perf_counter()
            model = fit(**more)
            out["seconds"] = time.perf_counter() - begun
            out["is"] = "model"
            out["maximum"] = str(getattr(model, "maximum", None))
            for name in ("neg_ll", "_neg_ll", "neg_log_likelihood"):
                try:
                    value = getattr(model, name)
                    value = float(value() if callable(value) else value)
                except Exception:
                    continue
                out["neg_ll"] = value
                break
            for name in ("params", "beta", "coef"):
                value = getattr(model, name, None)
                if value is not None:
                    value = np.ravel(np.asarray(value, dtype=float))
                    out["params"] = value.tolist()
                    break
            theta = getattr(model, "theta", None)
            if np.size(theta) == 1 and theta is not None:
                out["theta"] = float(theta)
            out["penalised"] = "penalizer" in more
        except TooLong:
            out["is"] = "too long"
        except Exception as e:
            kinds = [k.__name__ for k in type(e).__mro__]
            out.update({"is": "error", "kinds": kinds, "error": str(e)})
        finally:
            signal.alarm(0)
    out.setdefault("seconds", time.perf_counter() - begun)
    out["warned"] = sorted({str(w.message) for w in said})
    return out


def run(family, path, first, last):
    sys.path.insert(0, os.getcwd())
    import surpyval as s

    print(s.__file__, family, first, last, flush=True)
    s.Weibull.fit([1.0, 2.0, 3.0])
    signal.signal(signal.SIGALRM, stop)
    with open(path, "w") as f:
        for number in range(first, last):
            f.write(json.dumps(one(s, family, number)) + "\n")
            f.flush()


def read(folder):
    found = {}
    for name in sorted(os.listdir(folder)):
        if name.endswith(".jsonl"):
            for line in open(os.path.join(folder, name)):
                r = json.loads(line)
                found[name.split("_")[0], r["number"]] = r
    return found


def compare(new_dir, old_dir):
    new, old = read(new_dir), read(old_dir)
    both = [k for k in sorted(new) if k in old]
    lists = {
        k: []
        for k in (
            "RAISES, not a proven refusal",
            "LOWER likelihood",
            "HIGHER likelihood",
            "WARNING LOST",
            "SLOW",
            "TOO LONG",
            "RETURNS where the old one raised",
            "REFUSED, proven",
        )
    }
    for k in both:
        a, b = new[k], old[k]
        head = f"{k[0]} {k[1]} [{a['label']}]"
        if a["is"] == "error" and b["is"] == "model":
            proven = "NoFiniteMaximumError" in a["kinds"]
            to = (
                "REFUSED, proven" if proven else "RAISES, not a proven refusal"
            )
            was = f"was {b['maximum']} {b.get('neg_ll')} {b.get('params')}"
            text = f"{head} {a['kinds'][0]}: {a['error'][:260]} | {was}"
            lists[to].append(text)
        if a["is"] == "model" and b["is"] == "error":
            to = "RETURNS where the old one raised"
            text = f"{head} {a['maximum']} | {b['kinds'][0]}: "
            lists[to].append(text + b["error"][:160])
        if a["is"] == "too long" and b["is"] != "too long":
            lists["TOO LONG"].append(f"{head} was {b['seconds']:.1f} s")
        if a["seconds"] > 10 and a["seconds"] > 3 * b["seconds"]:
            text = f"{head} {b['seconds']:.1f} -> {a['seconds']:.1f} s"
            lists["SLOW"].append(text)
        if not a["is"] == b["is"] == "model":
            continue
        states = f"{b['maximum']} -> {a['maximum']}"
        f, g = a.get("neg_ll"), b.get("neg_ll")
        if f is not None and g is not None and not a["penalised"]:
            if f > g + 1e-6 or (np.isnan(f) and not np.isnan(g)):
                text = f"{head} {f - g:.3g} lower, {states}, now "
                text += f"{a.get('params')} was {b.get('params')} "
                text += f"said {[w[:90] for w in a['warned']]}"
                lists["LOWER likelihood"].append(text)
            if f < g - 1e-6:
                text = f"{head} {g - f:.3g} higher, {states}"
                lists["HIGHER likelihood"].append(text)
        if b["warned"] and not a["warned"]:
            text = f"{head} {states}, {b.get('params')} -> {a.get('params')}"
            text += f" | {[w[:200] for w in b['warned']]}"
            lists["WARNING LOST"].append(text)
    print(len(both), "cases by both;", end=" ")
    for name, one in (("new", new), ("old", old)):
        states = [one[k]["is"] for k in both]
        print(name, {q: states.count(q) for q in sorted(set(states))}, end=" ")
    print()
    for name, found in lists.items():
        print(f"\n== {name}: {len(found)}")
        for text in found:
            print("  ", text)


if __name__ == "__main__":
    what, *rest = sys.argv[1:]
    if what == "run":
        run(rest[0], rest[1], int(rest[2]), int(rest[3]))
    elif what == "compare":
        compare(*rest)
    else:
        np.set_printoptions(threshold=sys.maxsize)
        print(*case(rest[0], int(rest[1])), sep="\n")

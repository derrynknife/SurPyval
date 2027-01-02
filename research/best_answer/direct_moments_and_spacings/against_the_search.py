"""Fits by moments and by spacings of random data of fourteen kinds, by the
tree in PYTHONPATH, into a file; and two such files held against each other
with the product of spacings worked out in 60 digits.

    python against_the_search.py fit SEED SAMPLES OUT.json
    python against_the_search.py compare SEED SAMPLES NEW.json OLD.json
"""

import collections
import json
import sys
import warnings

import mpmath as mp
import numpy as np

import surpyval as sp

mp.mp.dps = 60
LOGS = ("Weibull", "LogLogistic", "LogNormal")
SEVEN = (*LOGS, "Normal", "Logistic", "Gumbel", "GumbelLEV")
KINDS = (
    "plain round cens left both counts one-age near tiny big tail far "
    "many-running two"
).split()


def samples(seed, many):
    rng = np.random.default_rng(seed)
    for i in range(many):
        kind = KINDS[i % len(KINDS)]
        N = int(rng.choice([2, 3, 4, 6, 10, 30, 200]))
        N = 2 if kind == "two" else N
        x = rng.weibull(rng.choice([0.5, 1, 3, 10]), N) * 10 + 1e-3
        c, n = np.zeros(N, int), np.ones(N, int)
        if kind in ("round", "counts"):
            x = np.round(x) + 1
        if kind in ("cens", "counts"):
            c = rng.choice([0, 1], N, p=[0.6, 0.4])
        if kind == "many-running":
            c = rng.choice([0, 1], N, p=[0.1, 0.9])
        if kind == "left":
            c = rng.choice([0, -1], N)
        if kind == "both":
            c = rng.choice([0, 1, -1], N)
        if kind == "counts":
            n = rng.integers(1, 50, N)
        if kind == "one-age":
            k = int(rng.integers(0, N))
            x[k:] = 5
            x[:k], c[:k] = rng.uniform(1, 9, k), rng.choice([1, -1], k)
        if kind == "near":
            x = 1000 * (1 + 10 ** -rng.uniform(3, 13) * rng.normal(size=N))
        if kind == "tiny":
            x = x * 10 ** -rng.uniform(5, 100)
        if kind == "big":
            x = x * 10 ** rng.uniform(5, 100)
        if kind == "tail":
            x = np.exp(rng.standard_t(1, N).clip(-40, 40))
        if kind == "far":
            x = x + 1e6
        yield i, kind, x, c, n


def fit(seed, many, out):
    found = []
    for i, kind, x, c, n in samples(seed, many):
        for how, laws in (("MPS", SEVEN), ("MOM", SEVEN[:2])):
            if how == "MOM" and np.any(c):
                continue
            for law in laws:
                row = {"i": i, "kind": kind, "how": how, "law": law}
                with warnings.catch_warnings(record=True) as said:
                    warnings.simplefilter("always")
                    try:
                        m = getattr(sp, law).fit(x, c, n, how=how)
                        row["params"] = [float(v) for v in m.params]
                        row["fun"] = float(m.res.fun)
                        row["by"] = m.optimizer
                    except Exception as error:
                        row["error"] = f"{type(error).__name__}: {error}"
                row["said"] = [str(each.message) for each in said]
                found.append(row)
    with open(out, "w") as file:
        json.dump(found, file)


def chances(law, z):
    """F, 1 - F and log f at ``z``."""
    if law in ("LogLogistic", "Logistic"):
        F, S = 1 / (1 + mp.exp(-z)), 1 / (1 + mp.exp(z))
        return F, S, mp.log(F) + mp.log(S)
    if law in ("LogNormal", "Normal"):
        F, S = mp.erfc(-z / mp.sqrt(2)) / 2, mp.erfc(z / mp.sqrt(2)) / 2
        return F, S, -z * z / 2 - mp.log(2 * mp.pi) / 2
    if law == "GumbelLEV":
        S, F, log_f = chances("Gumbel", -z)
        return F, S, log_f
    P = mp.exp(z)
    return -mp.expm1(-P), mp.exp(-P), z - P


def product(law, params, x, c, n):
    """The log of the product of spacings."""
    data = sp.SurpyvalData(x, c, n)
    first, second = (mp.mpf(v) for v in params)
    total, last = mp.mpf(0), None
    for age, flag, count in zip(data.x, data.c, data.n):
        y = mp.mpf(float(age))
        if law in ("Weibull", "LogLogistic"):
            z, slope = second * mp.log(y / first), second / y
        else:
            z = ((mp.log(y) if law in LOGS else y) - first) / second
            slope = 1 / second / (y if law in LOGS else 1)
        F, S, log_f = chances(law, z)
        count = int(count)
        if flag:
            total += count * mp.log(S if flag == 1 else F)
            continue
        total += (count - 1) * (log_f + mp.log(slope))
        total += mp.log(F if last is None else max(F - last[0], last[1] - S))
        last = F, S
    return total + mp.log(last[1])


def compare(seed, many, new, old):
    data = {each[0]: each[2:] for each in samples(seed, many)}
    tally = collections.Counter()
    with open(new) as one, open(old) as other:
        pairs = zip(json.load(one), json.load(other))
    for a, b in pairs:
        how = a["how"]
        if a.get("by") != "direct":
            same = all(a.get(k) == b.get(k) for k in ("params", "error"))
            same = same and a["said"] == b["said"]
            tally[how, "searched", "same" if same else "NOT THE SAME"] += 1
            if not same:
                print(a, b)
            continue
        tally[
            how, "direct", "with a warning" if a["said"] else "in silence"
        ] += 1
        for each in b["said"]:
            tally[how, "said by the search only", each[:50]] += 1
        if "error" in b:
            tally[how, "refused by the search", b["error"][:50]] += 1
            continue
        if how == "MOM":
            tally[how, "matched", a["fun"] <= max(b["fun"], 1e-6)] += 1
        elif a["fun"] > b["fun"] + 1e-11 * abs(b["fun"]):
            rows = data[a["i"]]
            one = product(a["law"], a["params"], *rows)
            two = product(b["law"], b["params"], *rows)
            level = one >= two - mp.mpf(10) ** -10
            tally[how, "level or higher in 60 digits", bool(level)] += 1
    for key, count in sorted(tally.items(), key=str):
        print(count, *key)


if __name__ == "__main__":
    task, seed, many, *files = sys.argv[1:]
    {"fit": fit, "compare": compare}[task](int(seed), int(many), *files)

"""Rows of the record that say a fit is proven: the registered fits, on random parts of their own data."""

import sys

sys.path.insert(0, ".")
import signal


def _late(*a):
    raise TimeoutError("slow")


signal.signal(signal.SIGALRM, _late)
import warnings, collections, time, tomllib, numpy as np, surpyval as sp

warnings.simplefilter("ignore")
np.seterr(all="ignore")
from surpyval.tests.conformance.registry import CASES
from surpyval.utils.no_maximum import NoFiniteMaximumError

T = float(sys.argv[1])
t0 = time.time()
rows = tomllib.load(
    open("surpyval/tests/conformance/proof_record.toml", "rb")
)["row"]
R = {n: (i, r) for i, r in enumerate(rows) for n in r.get("cases", [])}
cs = [
    c for c in CASES if R[c.name][1]["proven"] != "no" and R[c.name][0] >= 26
]
D = {c.name: (c.data() if callable(c.data) else c.data) for c in cs}
cnt = collections.defaultdict(collections.Counter)
s = 0
slow = set()


def part(d, r):
    d = dict(d)
    n = len(
        np.asarray(
            d.get("x", d.get("y", next(iter(d.values())))), dtype=object
        )
    )
    ids = next(
        (
            np.asarray(d[k])
            for k in ("i", "id", "unit", "ids")
            if k in d and d[k] is not None and np.shape(d[k]) == (n,)
        ),
        None,
    )
    if ids is None:
        keep = (
            np.sort(
                r.choice(
                    n, max(6, int(n * r.uniform(0.35, 0.8))), replace=False
                )
            )
            if n > 7
            else np.arange(n)
        )
    else:
        u = np.unique(ids)
        q = r.choice(
            u, max(2, int(len(u) * r.uniform(0.4, 0.9))), replace=False
        )
        keep = np.flatnonzero(np.isin(ids, q))
    o = {}
    for k, v in d.items():
        try:
            o[k] = (
                np.asarray(v)[keep]
                if not hasattr(v, "iloc") and np.shape(v) and len(v) == n
                else v.iloc[keep] if hasattr(v, "iloc") else v
            )
        except Exception:
            o[k] = v
    return o


while time.time() - t0 < T:
    for c in cs:
        if c.name in slow or time.time() - t0 > T:
            continue
        r = np.random.default_rng([61, s])
        t = time.time()
        signal.alarm(3)
        try:
            m = c.fit(part(D[c.name], r))
            signal.alarm(0)
        except TimeoutError:
            k = "slow"
            slow.add(c.name)
        except NoFiniteMaximumError:
            k = "refused"
        except Exception as e:
            k = "error " + type(e).__name__ + " " + str(e)[:60]
        else:
            E = m.maximum_exists
            k = f"{m.maximum}/{E}"
            try:
                if s < 2 and sp.from_dict(m.to_dict()).maximum_exists is not E:
                    k += " SAVE differs"
            except Exception as e:
                k += " SAVE " + type(e).__name__
        signal.alarm(0)
        cnt[c.name][k] += 1
        if not k.startswith("verified/True") and k != "refused":
            print(
                R[c.name][0],
                R[c.name][1]["proven"],
                c.name,
                k[:110],
                flush=True,
            )
        if time.time() - t > 2.5:
            slow.add(c.name)
    s += 1
    print("round", s, flush=True)
print("rounds", s, "slow", slow)
for c in cs:
    q = dict(cnt[c.name])
    f = set(k for k in q if not k.startswith("verified/True")) - {"refused"}
    if f or "SAVE" in str(q) or not q:
        print(R[c.name][0], R[c.name][1]["proven"], c.name, q)

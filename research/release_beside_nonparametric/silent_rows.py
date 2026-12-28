"""Is 0.37's Turnbull curve that of 0.36 on the rows that tell something?

    PYTHONPATH=<0.37> python silent_rows.py keep ROWS.json NEW.json
    PYTHONPATH=<0.36> python silent_rows.py fit ROWS.json OLD.json
    python silent_rows.py compare OLD.json NEW.json

0.37 leaves out a row whose range holds every place at which the others can
have failed (#2447). ``keep`` fits the samples of ``nonparametric.py`` whole
and notes which rows it kept, ``fit`` fits those rows alone, and ``compare``
sets the curves side by side; and the bounds, where no unit is running among
the rows kept (there 0.37's variance is another, #2452) or in a window.
"""

import json
import sys
import warnings

import nonparametric as beside
import numpy as np


def key(x, c, tl, tr):
    x = np.ravel(np.asarray(x, dtype=float))
    low = 0.0 if c == -1 else float(x[0])
    high = 0.0 if c == 1 else float(x[-1])
    return low, high, int(c), max(float(tl), 0.0), float(tr)


def rows_of(data):
    n = len(data["c"])
    tl = data.get("tl", np.full(n, -np.inf))
    tr = data.get("tr", np.full(n, np.inf))
    return [key(*row) for row in zip(data["x"], data["c"], tl, tr)]


def fits(what, path, out, seeds=40):
    import surpyval

    looked, kept = [], {}
    if what == "keep":
        turnbull = sys.modules["surpyval.univariate.nonparametric.turnbull"]
        telling, read, last = turnbull._telling, turnbull._read, [None]

        def reads(x, c, t):
            last[0] = [key(u, v, *w) for u, v, w in zip(x, c, np.asarray(t))]
            return read(x, c, t)

        def tells(*args):
            found = telling(*args)
            if len(last[0]) == found.size:
                looked.append((last[0], found.tolist()))
            return found

        turnbull._telling, turnbull._read = tells, reads
    else:
        with open(path) as f:
            kept = json.load(f)
    answers = {}
    for name, (group, make, _) in beside.CASES.items():
        for seed in range(seeds if group == "turnbull" else 0):
            d, at = beside.Draw(name, seed), f"{name}|{seed}"
            make(d)
            data = d.data
            if what == "fit":
                if at not in kept:
                    continue
                some = np.array(kept[at])
                data = {k: v[some] for k, v in data.items()}
            looked.clear()
            try:
                m = surpyval.Turnbull.fit(
                    **data, turnbull_estimator=name.split()[1]
                )
            except ValueError:
                continue
            if what == "keep":
                if not looked:
                    continue
                keys, said = max(looked, key=lambda each: len(each[1]))
                if all(said):
                    continue
                said = dict(zip(keys, said))
                kept[at] = [said[row] for row in rows_of(data)]
            t = beside.ages(None, d, d.data["x"])
            c = np.asarray(d.data["c"])[np.array(kept[at])]
            plain = not np.any(c == 1) and "tr" not in d.data
            cb = m.cb(t).ravel().tolist() if plain else []
            answers[at] = [m.sf(t).tolist(), cb]
    with open(out, "w") as f:
        json.dump(answers, f)
    if what == "keep":
        with open(path, "w") as f:
            json.dump(kept, f)


def compare(old, new):
    with open(old) as f, open(new) as g:
        old, new = json.load(f), json.load(g)
    for what, k in (("curves", 0), ("bounds", 1)):
        far = {
            at: float(np.nanmax(np.abs(np.subtract(old[at][k], new[at][k]))))
            for at in old
            if old[at][k]
        }
        print(what, len(far), "furthest apart", max(far.values()))
        print("   over 1e-6:", {a: v for a, v in far.items() if v > 1e-6})


if __name__ == "__main__":
    warnings.simplefilter("ignore")
    what, *paths = sys.argv[1:]
    compare(*paths) if what == "compare" else fits(what, *paths)
